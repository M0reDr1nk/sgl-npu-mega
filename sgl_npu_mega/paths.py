"""Runtime path helpers for the pure-native sgl-npu-mega plugin."""

from __future__ import annotations

from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent


def resolve_operator_home() -> Path:
    """Return the package root; native CANN children require no custom .so payload."""
    return _PKG_ROOT


def ensure_operator_home() -> Path:
    """No-op compatibility hook retained for callers that initialize plugin paths."""
    return resolve_operator_home()


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home
