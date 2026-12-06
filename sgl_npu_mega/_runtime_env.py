"""Backward-compatible import path; prefer :mod:`sgl_npu_mega.paths`."""

from sgl_npu_mega.paths import (
    ensure_operator_home,
    packaged_ascendc_root,
    packaged_native_root,
    resolve_operator_home,
)

ensure_runtime_env = ensure_operator_home
packaged_payload_root = packaged_ascendc_root
resolve_mega_kernel_home = resolve_operator_home

__all__ = [
    "ensure_operator_home",
    "ensure_runtime_env",
    "packaged_ascendc_root",
    "packaged_native_root",
    "packaged_payload_root",
    "resolve_operator_home",
    "resolve_mega_kernel_home",
]
