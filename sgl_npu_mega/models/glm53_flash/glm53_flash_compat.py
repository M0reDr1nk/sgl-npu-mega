"""GLM-5.3-Flash runtime switches and standard CANN capability diagnostics."""

from __future__ import annotations

from pathlib import Path

from sgl_npu_mega.integration.env import env_flag

# Default OneShot ceiling outside the aligned TP8 Verify and Draft cases.
_P2P_MAX_BYTES = 192 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024


def static_tuning_enabled() -> bool:
    """Return whether startup TP-coordinated static graph tuning is enabled."""
    return env_flag("SGLANG_GLM53_FLASH_MK_STATIC_TUNING", default=True, strict=True)


def p2p_max_bytes() -> int:
    """Return the fixed BF16 P2P OneShot payload ceiling in bytes (192 KiB) for GLM-5.3-Flash."""
    return _P2P_MAX_BYTES


def p2p_twoshot_max_bytes() -> int:
    """Return the BF16 P2P Direct-Push TwoShot payload ceiling in bytes (2 MiB) for GLM-5.3-Flash."""
    return _P2P_TWOSHOT_MAX_BYTES


def verify_p2p_device(head, input_ids):
    """Select only the 192 KiB BF16 TP8 Verify reduction."""
    if (input_ids.device.type == "npu" and head.tp_size == 8
            and input_ids.numel() * head.weight.shape[-1] * 2 == _P2P_MAX_BYTES):
        return input_ids.device.index
    return None


def _oneshot_limit(suffix_device, verify_device):
    if verify_device is not None:
        from sgl_npu_mega.operators.collectives.provider import _vector_core_count

        # 98304 BF16 elements = 12 complete vectors per lane per rank.
        if _vector_core_count(verify_device) == 64 and _P2P_MAX_BYTES % (64 * 8 * 32) == 0:
            return 128 * 1024
    if suffix_device is not None:
        from sgl_npu_mega.operators.collectives.provider import _vector_core_count

        # The 128 KiB TP8 suffix divides evenly across 64 fixed lanes.
        if _vector_core_count(suffix_device) == 64:
            return 64 * 1024
    return p2p_max_bytes()


def flash_p2p_policy(suffix_device=None, *, verify_device=None):
    """Apply GLM-5.3-Flash BF16 P2P OneShot/TwoShot payload ceilings during collective preflight."""
    from sgl_npu_mega.operators.collectives.provider import override_p2p_max_bytes

    return override_p2p_max_bytes(_oneshot_limit(suffix_device, verify_device), p2p_twoshot_max_bytes=p2p_twoshot_max_bytes())


def use_flash_prepared_collectives(suffix_device=None, *, verify_device=None):
    """Pin P2P Vector lanes and apply GLM-5.3-Flash P2P byte ceilings for graph capture."""
    from sgl_npu_mega.operators.collectives.provider import use_prepared_collectives

    return use_prepared_collectives(
        p2p_fixed_lanes=True,
        p2p_max_bytes=_oneshot_limit(suffix_device, verify_device),
        p2p_twoshot_max_bytes=p2p_twoshot_max_bytes(),
    )


def standard_cann_status(toolkit_path: str | None = None) -> dict[str, object]:
    """Collect standard CANN compatibility status for startup diagnostics and audit reports."""
    if toolkit_path is None:
        from sgl_npu_mega.operators.native.toolkit import active_toolkit_root

        toolkit_path = active_toolkit_root()
    root = Path(toolkit_path).expanduser() if toolkit_path else None
    if root is None or not root.is_dir():
        return dict.fromkeys(("cann_root", "standard_cann_only", "pki_flag_drain_required", "clamped_gmm1_swiglu_supported",
                              "clamped_swiglu_mx_quant_supported", "fused_recurrent_kda_supported"))

    from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports
    from sgl_npu_mega.operators.native.pool_key_indexer import pki_flag_drain_required
    from sgl_npu_mega.operators.native.swiglu_mx_quant import supports_swiglu_mx_quant
    from .operators.glm53_flash_kda_ops import _toolkit_supports_fused_recurrent_kda

    # Reading diagnostics must never stage an OPP overlay.
    path, needs_overlay = str(root), pki_flag_drain_required(root)
    return {
        "cann_root": path,
        "standard_cann_only": not needs_overlay,
        "pki_flag_drain_required": needs_overlay,
        "clamped_gmm1_swiglu_supported": toolkit_op_supports(
            path, "GroupedMatmulSwigluQuantV2", cfg_glob="aic-ascend950-ops-info-transformer.json",
            attrs=("swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "round_mode", "scale_alg", "dst_type_max"),
        ),
        "clamped_swiglu_mx_quant_supported": supports_swiglu_mx_quant(path),
        "fused_recurrent_kda_supported": _toolkit_supports_fused_recurrent_kda(path),
    }


__all__ = [
    "flash_p2p_policy",
    "p2p_max_bytes",
    "p2p_twoshot_max_bytes",
    "standard_cann_status",
    "static_tuning_enabled",
    "use_flash_prepared_collectives",
    "verify_p2p_device",
]
