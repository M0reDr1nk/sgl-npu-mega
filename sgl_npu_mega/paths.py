"""Runtime path helpers for the sgl-npu-mega plugin."""

from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_PKG_RUNTIME = _PKG_ROOT / "operators" / "runtime"

#: AscendC payload library. ``blockrt_ops.so`` is the pre-2026-12 name and is
#: still accepted so an older build tree or an ``MK_OPERATOR_HOME`` override
#: keeps working; new builds emit ``ascendc_ops.so``.
PAYLOAD_SO_NAME = "ascendc_ops.so"
LEGACY_PAYLOAD_SO_NAME = "blockrt_ops.so"
_PAYLOAD_SO_NAMES = (PAYLOAD_SO_NAME, LEGACY_PAYLOAD_SO_NAME)


def _payload_so(home: Path) -> Path | None:
    """Return the payload library under ``home``, new name first."""
    for name in _PAYLOAD_SO_NAMES:
        for candidate in (home / name, home / "lib" / name):
            if candidate.is_file():
                return candidate
    return None


@lru_cache(maxsize=1)
def packaged_ascendc_root() -> Path | None:
    """Return the AscendC payload packaged inside the wheel, if present."""
    for candidate in (
        _PKG_RUNTIME,
        _PKG_ROOT / "operators" / "ascendc",
        _PKG_ROOT / "ascendc",
    ):
        if _payload_so(candidate) is not None:
            return candidate
    return None


packaged_native_root = packaged_ascendc_root


def _has_payload_so(home: Path) -> bool:
    return _payload_so(home) is not None


def _operator_home_from(path: Path) -> Path:
    if _payload_so(path / "lib") is not None:
        return (path / "lib").resolve().parent  # legacy output/ with lib/
    return path.resolve()


def resolve_operator_home() -> Path:
    """AscendC payload root passed to blade as ``MK_OPERATOR_HOME``.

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
        if not _has_payload_so(path):
            continue
        resolved = _operator_home_from(path)
        if packaged_resolved is not None and resolved != packaged_resolved:
            payload = _payload_so(resolved)
            warnings.warn(
                f"{key}={resolved} contains "
                f"{payload.name if payload is not None else PAYLOAD_SO_NAME} and overrides "
                f"the installed wheel payload at {packaged_resolved}. "
                "Unset it to use the wheel.",
                RuntimeWarning,
                stacklevel=2,
            )
        return resolved
    if packaged is not None:
        return packaged.resolve()
    return (_PKG_ROOT.parent / "output" / "ascendc").resolve()


def ascendc_payload_so() -> Path:
    """Locate the AscendC payload library for this process.

    The selected directory must match ``resolve_operator_home()`` so the
    Python extension cannot come from one payload while blade resolves
    kernels from another.
    """
    home = resolve_operator_home()
    found = _payload_so(home)
    if found is not None:
        return found.resolve()
    candidates = tuple(
        home / name for name in _PAYLOAD_SO_NAMES
    ) + tuple(home / "lib" / name for name in _PAYLOAD_SO_NAMES)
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
        f"{PAYLOAD_SO_NAME} not found. Install a platform wheel or run "
        f"scripts/build.sh. Looked in: {searched}"
    )


#: Pre-2026-12 name of :func:`ascendc_payload_so`.
blockrt_ops_so = ascendc_payload_so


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
    if _has_payload_so(home) or (home / "kernels").is_dir():
        os.environ["MK_OPERATOR_HOME"] = str(home)
        declare_operator_objects(home)
    return home


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home
