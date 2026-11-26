"""AscendC runtime payload shipped inside the platform wheel."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_PKG_RUNTIME = _PKG_ROOT / "operators" / "runtime"


@lru_cache(maxsize=1)
def packaged_ascendc_root() -> Path | None:
    """Wheel payload: ``operators/runtime`` (``blockrt_ops.so`` and kernel objects)."""
    for candidate in (
        _PKG_RUNTIME,
        _PKG_ROOT / "operators" / "ascendc",  # transitional
        _PKG_ROOT / "ascendc",  # legacy wheels
    ):
        if (candidate / "blockrt_ops.so").is_file():
            return candidate
    return None


# Backward-compatible aliases
packaged_native_root = packaged_ascendc_root


def _has_blockrt_ops(home: Path) -> bool:
    return (home / "blockrt_ops.so").is_file() or (
        home / "lib" / "blockrt_ops.so"
    ).is_file()


def resolve_operator_home() -> Path:
    """AscendC payload root passed to blockrt as ``MK_OPERATOR_HOME``."""
    for key in ("MK_OPERATOR_HOME", "MEGA_KERNEL_HOME"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if _has_blockrt_ops(path):
            if (path / "lib" / "blockrt_ops.so").is_file():
                return (path / "lib").resolve().parent  # legacy output/ with lib/
            return path.resolve()
    packaged = packaged_ascendc_root()
    if packaged is not None:
        return packaged
    dev = (_PKG_ROOT.parent / "output" / "ascendc").resolve()
    if _has_blockrt_ops(dev):
        return dev
    return (_PKG_ROOT.parent / "output" / "ascendc").resolve()


def blockrt_ops_so() -> Path:
    from blockrt.artifacts import operator_blockrt_so

    ensure_operator_home()
    path = operator_blockrt_so()
    if not path.is_file():
        raise FileNotFoundError(
            f"blockrt_ops.so not found under {resolve_operator_home()}. "
            "Install a platform wheel or run scripts/build.sh."
        )
    return path


def packaged_operator_source_root() -> Path | None:
    """AscendC sources shipped at ``operators/ascendc`` for runtime fusion."""
    candidate = _PKG_ROOT / "operators" / "ascendc"
    if candidate.is_dir():
        return candidate
    return None


def ensure_operator_sources() -> Path | None:
    """Publish the packaged operator sources. An explicit export wins."""
    root = packaged_operator_source_root()
    if root is not None:
        os.environ.setdefault("MK_OPERATOR_SOURCE_DIR", str(root.resolve()))
    return root


def ensure_operator_home() -> Path:
    ensure_operator_sources()
    home = resolve_operator_home()
    os.environ["MK_OPERATOR_HOME"] = str(home)
    so = home / "blockrt_ops.so"
    if not so.is_file():
        so = home / "lib" / "blockrt_ops.so"
    if so.is_file():
        lib_dir = str(so.parent)
        current = os.environ.get("LD_LIBRARY_PATH", "")
        if lib_dir not in {p for p in current.split(os.pathsep) if p}:
            os.environ["LD_LIBRARY_PATH"] = (
                f"{lib_dir}{os.pathsep}{current}" if current else lib_dir
            )
    return home


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home