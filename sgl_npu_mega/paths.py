"""Runtime path helpers for the sgl-npu-mega plugin."""

from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_PKG_RUNTIME = _PKG_ROOT / "operators" / "runtime"


@lru_cache(maxsize=1)
def packaged_ascendc_root() -> Path | None:
    """Return the AscendC payload packaged inside the wheel, if present."""
    for candidate in (
        _PKG_RUNTIME,
        _PKG_ROOT / "operators" / "ascendc",
        _PKG_ROOT / "ascendc",
    ):
        if (candidate / "blockrt_ops.so").is_file():
            return candidate
    return None


packaged_native_root = packaged_ascendc_root


def _has_blockrt_ops(home: Path) -> bool:
    return (home / "blockrt_ops.so").is_file() or (
        home / "lib" / "blockrt_ops.so"
    ).is_file()


def _operator_home_from(path: Path) -> Path:
    if (path / "lib" / "blockrt_ops.so").is_file():
        return (path / "lib").resolve().parent  # legacy output/ with lib/
    return path.resolve()


def resolve_operator_home() -> Path:
    """AscendC payload root passed to blockrt as ``MK_OPERATOR_HOME``.

    Precedence: an explicit payload directory, the installed wheel payload, then
    the development build tree. A native-only install has no payload and keeps
    blade's own resolution untouched.
    """
    packaged = packaged_ascendc_root()
    packaged_resolved = packaged.resolve() if packaged is not None else None
    for key in ("MK_OPERATOR_HOME", "MEGA_KERNEL_HOME"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not _has_blockrt_ops(path):
            continue
        resolved = _operator_home_from(path)
        if packaged_resolved is not None and resolved != packaged_resolved:
            warnings.warn(
                f"{key}={resolved} contains blockrt_ops.so and overrides "
                f"the installed wheel payload at {packaged_resolved}. "
                "Unset it to use the wheel.",
                RuntimeWarning,
                stacklevel=2,
            )
        return resolved
    if packaged is not None:
        return packaged.resolve()
    return (_PKG_ROOT.parent / "output" / "ascendc").resolve()


def blockrt_ops_so() -> Path:
    """Locate the AscendC ``blockrt_ops.so`` payload for this process."""
    candidates: list[Path] = []
    packaged = packaged_ascendc_root()
    if packaged is not None:
        candidates.append(packaged / "blockrt_ops.so")
    for key in ("MK_OPERATOR_HOME", "MEGA_KERNEL_HOME"):
        raw = os.environ.get(key, "").strip()
        if raw:
            home = Path(raw).expanduser()
            candidates.extend(
                (home / "blockrt_ops.so", home / "lib" / "blockrt_ops.so")
            )
    dev = _PKG_ROOT.parent / "output" / "ascendc"
    candidates.extend(
        (
            dev / "blockrt_ops.so",
            _PKG_ROOT / "operators" / "runtime" / "blockrt_ops.so",
        )
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    try:
        from blade.graph.artifacts import (  # pylint: disable=import-outside-toplevel
            operator_blockrt_so,
        )

        ensure_operator_home()
        path = Path(operator_blockrt_so())
        if path.is_file():
            return path.resolve()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "blockrt_ops.so not found. Install a platform wheel or run scripts/build.sh. "
        f"Looked in: {searched}"
    )


def declare_operator_objects(home: Path) -> None:
    """Bind kernel object names to absolute ``.o`` paths for this process."""
    objects: dict[str, str] = {}
    manifest = home / "artifacts.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        kernels = payload.get("kernels") if isinstance(payload, dict) else None
        if isinstance(kernels, dict):
            for name, rel in kernels.items():
                path = (home / str(rel)).resolve()
                if path.is_file():
                    objects[str(name)] = str(path)
    kernels_dir = home / "kernels"
    if kernels_dir.is_dir():
        for obj in sorted(kernels_dir.glob("*.o")):
            objects.setdefault(obj.stem, str(obj.resolve()))
    if not objects:
        return
    from blade.graph import artifacts  # pylint: disable=import-outside-toplevel

    declare = getattr(artifacts, "declare", None)
    if declare is not None:
        declare(objects)


def ensure_operator_home() -> Path:
    """Publish the AscendC payload, if this install carries one.

    A native-only wheel has no AscendC payload; in that case leave
    ``MK_OPERATOR_HOME`` unset so blade's native operator resolution is
    unchanged.
    """
    home = resolve_operator_home()
    if _has_blockrt_ops(home) or (home / "kernels").is_dir():
        os.environ["MK_OPERATOR_HOME"] = str(home)
        declare_operator_objects(home)
    return home


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home
