"""Generic tensor address-binding, staging, and pointer-stability primitives.

Graphs captured by BlockRT hard-bind the ``data_ptr()`` of every external
tensor. This module provides model-agnostic primitives for:

1. Snapshotting and verifying persistent tensor pools (KV caches, rope tables).
2. Copying per-step dynamic tensors into fixed capture/staging buffers.
3. Directly binding stable caller buffers and detecting address drift.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection
from typing import Any

import torch


class AddressChangedError(RuntimeError):
    """Raised when a directly bound input tensor moved to a new address/layout."""


def ptr_snapshot(value: Any) -> Any:
    """Comparable address fingerprint of a tensor or sequence of tensors."""
    if isinstance(value, (list, tuple)):
        return tuple(x.data_ptr() for x in value if isinstance(x, torch.Tensor))
    if isinstance(value, torch.Tensor):
        return value.data_ptr()
    return None


def fast_pool_snapshot(value: Any) -> Any:
    """O(1) address fingerprint for large per-layer tensor pools."""
    if isinstance(value, (list, tuple)):
        n = len(value)
        first = value[0].data_ptr() if n and isinstance(value[0], torch.Tensor) else None
        last = value[-1].data_ptr() if n and isinstance(value[-1], torch.Tensor) else None
        return (type(value).__name__, n, first, last)
    if isinstance(value, torch.Tensor):
        return ("tensor", value.data_ptr())
    return None


def tensor_meta(tensor: torch.Tensor) -> tuple[int, tuple[int, ...], torch.dtype]:
    """Return ``(data_ptr, shape, dtype)`` for direct-binding checks."""
    return (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)


def tensor_layout_meta(tensor: torch.Tensor | None):
    """Include strides and device for contracts that bind an exact tensor view."""
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def copy_into(
    dst: torch.Tensor,
    src: torch.Tensor,
    name: str,
    *,
    prefix: str = "tensor_bind",
) -> bool:
    """Copy ``src`` into fixed buffer ``dst`` on the current stream.

    Returns ``True`` when a copy was issued, ``False`` when skipped because
    ``src`` already aliases ``dst`` (same ``data_ptr()``). Raises on type,
    shape, or dtype mismatch.
    """
    if not isinstance(src, torch.Tensor):
        raise TypeError(
            f"[{prefix}] sync '{name}': expected torch.Tensor, got {type(src)}"
        )
    if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
        raise RuntimeError(
            f"[{prefix}] sync '{name}': incoming shape={tuple(src.shape)} "
            f"dtype={src.dtype} does not match the bound buffer "
            f"shape={tuple(dst.shape)} dtype={dst.dtype}. The captured graph "
            f"reads this buffer at a fixed address/layout; refusing to run "
            f"with mismatched inputs."
        )
    if src.data_ptr() == dst.data_ptr():
        return False
    dst.copy_(src, non_blocking=True)
    return True


def verify_bound_tensor(
    expected_meta: tuple[int, tuple[int, ...], torch.dtype],
    src: Any,
    name: str,
    *,
    label: str = "replay input",
) -> None:
    """Raise :class:`AddressChangedError` if a directly bound tensor moved."""
    if not isinstance(src, torch.Tensor):
        raise AddressChangedError(f"{label} {name!r} is no longer a tensor")
    current = tensor_meta(src)
    if current != expected_meta:
        raise AddressChangedError(
            f"{label} {name!r} moved: expected={expected_meta} got={current}"
        )


def verify_persistent_addrs(
    persistent_addrs: dict[str, Any],
    obj: Any,
    *,
    snapshot_fn: Callable[[Any], Any] = ptr_snapshot,
    error_prefix: str = "persistent tensor",
) -> None:
    """Verify every persistent field still points to its captured address."""
    for name, expected in persistent_addrs.items():
        actual = snapshot_fn(getattr(obj, name, None))
        if actual != expected:
            raise RuntimeError(
                f"{error_prefix} '{name}' address changed "
                f"(bound={expected}, current={actual}). The graph is "
                "hard-bound to the addresses from capture."
            )


def _iter_public_field_names(obj: Any, *, dataclass_only: bool = False) -> list[str]:
    names: list[str] = []
    if dataclasses.is_dataclass(obj):
        names.extend(f.name for f in dataclasses.fields(obj))
    if not dataclass_only:
        for name in dir(obj):
            if not name.startswith("_"):
                names.append(name)
    return list(dict.fromkeys(names))


class FieldBinder:
    """Three-state (ignored / persistent / dynamic) tensor binder for batch objects."""

    def __init__(
        self,
        *,
        dynamic: dict[str, torch.Tensor],
        bound: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
        persistent_addrs: dict[str, Any],
        persistent_refs: list[Any],
        copy_prefix: str = "tensor_bind",
        bound_label: str = "replay input",
        persistent_error_prefix: str = "persistent tensor",
        snapshot_fn: Callable[[Any], Any] = ptr_snapshot,
    ) -> None:
        self.dynamic = dynamic
        self.bound = bound
        self.persistent_addrs = persistent_addrs
        self.persistent_refs = persistent_refs
        self._copy_prefix = copy_prefix
        self._bound_label = bound_label
        self._persistent_error_prefix = persistent_error_prefix
        self._snapshot_fn = snapshot_fn

    @classmethod
    def bind_inplace(
        cls,
        bound_obj: Any,
        *,
        ignored_fields: Collection[str] = (),
        persistent_fields: Collection[str] = (),
        copy_prefix: str = "tensor_bind",
        snapshot_fn: Callable[[Any], Any] = ptr_snapshot,
    ) -> "FieldBinder":
        """Bind an already-captured batch object's tensors in place."""
        ignored = frozenset(ignored_fields)
        persistent = frozenset(persistent_fields)
        persistent_addrs: dict[str, Any] = {}
        persistent_refs: list[Any] = []
        dynamic: dict[str, torch.Tensor] = {}

        for name in _iter_public_field_names(bound_obj, dataclass_only=False):
            if name in ignored or not hasattr(bound_obj, name):
                continue
            value = getattr(bound_obj, name)
            if isinstance(value, (list, tuple)) or (
                isinstance(value, torch.Tensor)
                and (value.dim() == 0 or name in persistent)
            ):
                persistent_addrs[name] = snapshot_fn(value)
                persistent_refs.append(value)
            elif isinstance(value, torch.Tensor):
                dynamic[name] = value

        return cls(
            dynamic=dynamic,
            bound={},
            persistent_addrs=persistent_addrs,
            persistent_refs=persistent_refs,
            copy_prefix=copy_prefix,
            snapshot_fn=snapshot_fn,
        )

    @classmethod
    def stage_object(
        cls,
        source_obj: Any,
        *,
        ignored_fields: Collection[str] = (),
        is_persistent: Callable[[str, torch.Tensor], bool] | None = None,
        bind_direct: bool = False,
        copy_prefix: str = "tensor_bind",
        bound_label: str = "replay input",
        persistent_error_prefix: str = "persistent tensor",
        snapshot_fn: Callable[[Any], Any] = ptr_snapshot,
    ) -> tuple[Any, "FieldBinder"]:
        """Clone a dataclass batch object with staged or directly bound tensors."""
        ignored = frozenset(ignored_fields)
        dynamic: dict[str, torch.Tensor] = {}
        bound: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
        persistent_addrs: dict[str, Any] = {}
        persistent_refs: list[Any] = []

        staged = object.__new__(type(source_obj))
        for name in _iter_public_field_names(source_obj, dataclass_only=True):
            if not hasattr(source_obj, name):
                continue
            try:
                value = getattr(source_obj, name)
            except AttributeError:
                continue
            if name in ignored:
                setattr(staged, name, value)
                continue
            if (
                value is None
                or isinstance(value, (list, tuple))
                or not isinstance(value, torch.Tensor)
            ):
                if isinstance(value, (list, tuple)):
                    persistent_addrs[name] = snapshot_fn(value)
                    persistent_refs.append(value)
                setattr(staged, name, value)
                continue
            if value.ndim == 0:
                persistent_addrs[name] = snapshot_fn(value)
                persistent_refs.append(value)
                setattr(staged, name, value)
                continue
            if is_persistent is not None and is_persistent(name, value):
                persistent_addrs[name] = snapshot_fn(value)
                persistent_refs.append(value)
                setattr(staged, name, value)
                continue
            if bind_direct:
                bound[name] = tensor_meta(value)
                setattr(staged, name, value)
                continue
            buf = torch.empty(value.shape, dtype=value.dtype, device=value.device)
            buf.copy_(value)
            dynamic[name] = buf
            setattr(staged, name, buf)

        binder = cls(
            dynamic=dynamic,
            bound=bound,
            persistent_addrs=persistent_addrs,
            persistent_refs=persistent_refs,
            copy_prefix=copy_prefix,
            bound_label=bound_label,
            persistent_error_prefix=persistent_error_prefix,
            snapshot_fn=snapshot_fn,
        )
        return staged, binder

    def sync(
        self,
        incoming: Any,
        *,
        check_persistent: bool = True,
        skip_missing_dynamic: bool = False,
        field_name_prefix: str = "",
    ) -> None:
        """Refresh dynamic buffers and verify bound/persistent addresses."""
        if check_persistent:
            verify_persistent_addrs(
                self.persistent_addrs,
                incoming,
                snapshot_fn=self._snapshot_fn,
                error_prefix=self._persistent_error_prefix,
            )
        for name, dst in self.dynamic.items():
            src = getattr(incoming, name, None)
            if src is None and skip_missing_dynamic:
                continue
            copy_into(dst, src, f"{field_name_prefix}{name}", prefix=self._copy_prefix)
        for name, meta in self.bound.items():
            verify_bound_tensor(
                meta,
                getattr(incoming, name, None),
                name,
                label=self._bound_label,
            )
