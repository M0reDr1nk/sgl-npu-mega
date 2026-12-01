"""AscendC runtime payload shipped inside the platform wheel."""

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


def _operator_home_from(path: Path) -> Path:
    if (path / "lib" / "blockrt_ops.so").is_file():
        return (path / "lib").resolve().parent  # legacy output/ with lib/
    return path.resolve()


def resolve_operator_home() -> Path:
    """AscendC payload root passed to blockrt as ``MK_OPERATOR_HOME``."""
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
        return packaged
    dev = (_PKG_ROOT.parent / "output" / "ascendc").resolve()
    if _has_blockrt_ops(dev):
        return dev
    return (_PKG_ROOT.parent / "output" / "ascendc").resolve()


def blockrt_ops_so() -> Path:
    from blade.graph.artifacts import operator_blockrt_so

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


def _warn_wheel_override(key: str, chosen: Path, packaged: Path) -> None:
    warnings.warn(
        f"{key}={chosen} overrides the installed wheel path {packaged}. "
        "Unset it to use the wheel.",
        RuntimeWarning,
        stacklevel=3,
    )


def ensure_operator_sources() -> Path | None:
    """Publish the packaged operator sources. An explicit export wins."""
    root = packaged_operator_source_root()
    if root is not None:
        packaged = root.resolve()
        preset = os.environ.get("MK_OPERATOR_SOURCE_DIR", "").strip()
        if preset:
            chosen = Path(preset).expanduser().resolve()
            if chosen != packaged:
                _warn_wheel_override("MK_OPERATOR_SOURCE_DIR", chosen, packaged)
        os.environ.setdefault("MK_OPERATOR_SOURCE_DIR", str(packaged))
    catlass = _PKG_ROOT / "third_party"
    preset_catlass = os.environ.get("MK_CATLASS_ROOT", "").strip()
    if preset_catlass and (catlass / "catlass_a5" / "include").is_dir():
        chosen = Path(preset_catlass).expanduser().resolve()
        packaged = catlass.resolve()
        if chosen != packaged:
            _warn_wheel_override("MK_CATLASS_ROOT", chosen, packaged)
    return root


def declare_operator_objects(home: Path) -> None:
    """Tell blockrt the absolute ``.o`` paths. blockrt does not infer the layout."""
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
    import blade.graph.artifacts as artifacts

    declare = getattr(artifacts, "declare", None)
    if declare is None:
        return
    declare(objects)


def ensure_operator_home() -> Path:
    """Publish the operator payload.

    ``blockrt_ops.so`` is loaded by absolute path, and its RPATH is ``$ORIGIN``.
    ``LD_LIBRARY_PATH`` is left alone: glibc reads it at process start, so
    writing it here would not change library search for this process. CANN's
    ``libascendcl.so`` still has to be on the search path before the process
    starts.
    """
    ensure_operator_sources()
    home = resolve_operator_home()
    os.environ["MK_OPERATOR_HOME"] = str(home)
    declare_operator_objects(home)
    return home


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home