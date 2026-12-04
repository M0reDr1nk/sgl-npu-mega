"""Runtime path helpers for the pure-native sgl-npu-mega plugin."""

from __future__ import annotations

from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_PKG_RUNTIME = _PKG_ROOT / "operators" / "runtime"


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


def resolve_operator_home() -> Path:
    """Return the package root; native CANN children require no custom .so payload."""
    return _PKG_ROOT


def ensure_operator_home() -> Path:
    """No-op compatibility hook retained for callers that initialize plugin paths."""
    return resolve_operator_home()


def blockrt_ops_so() -> Path:
    """Locate the AscendC ``blockrt_ops.so`` used by the restored Python sample."""
    candidates: list[Path] = []
    packaged = packaged_ascendc_root()
    if packaged is not None:
        candidates.append(packaged / "blockrt_ops.so")
    try:
        from blade.graph.artifacts import operator_blockrt_so

        candidates.append(Path(operator_blockrt_so()))
    except Exception:
        pass
    repo_root = _PKG_ROOT.parent
    candidates.extend(
        (
            repo_root / "output" / "ascendc" / "blockrt_ops.so",
            _PKG_ROOT / "operators" / "runtime" / "blockrt_ops.so",
        )
    )
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "blockrt_ops.so not found. Install a platform wheel or run scripts/build.sh. "
        f"Looked in: {searched}"
    )


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home
