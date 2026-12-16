"""Built-in CANN SwigluMxQuant fusing clamped SwiGLU and dynamic MXFP8 quantization.

Fuses ``npu_clipped_swiglu(alpha=1, limit=clamp_limit, bias=0,
interleaved=False, clamp_mode=0)`` followed by
``npu_dynamic_mx_quant(dst_type=float8_e4m3fn)`` into a single built-in CANN
vector kernel ``SwigluMxQuant(swiglu_mode=2, activate_left=True)``,
eliminating intermediate BF16 HBM writeback and reload. On CANN toolkits
lacking clamping attributes (such as CANN 9.2.0), OPP pre-checks and compile
fallbacks automatically raise ``UnsupportedNativeCapture`` so callers revert
to ``ClippedSwiglu + DynamicMxQuant`` without breaking capture.
"""

from functools import cache

import torch
from ._helpers import a5_op

from .toolkit import active_toolkit_root as _active_toolkit_root, toolkit_op_supports


_CLAMPED_SWIGLU_MX_QUANT_ATTRS = (
    "activate_dim",
    "activate_left",
    "swiglu_mode",
    "clamp_limit",
    "glu_alpha",
    "glu_bias",
    "group_mode",
    "axis",
    "dst_type",
    "round_mode",
    "scale_alg",
    "max_dtype_value",
)


@cache
def _toolkit_supports_clamped_swiglu_mx_quant(toolkit_path: str) -> bool:
    """Check whether the built-in CANN OPP SwigluMxQuant supports all clamped SwiGLU attributes.

    On older CANN builds (such as CANN 9.2.0) whose built-in OPP omits the
    clamping attributes, intercept early and raise UnsupportedNativeCapture
    instead of failing later with a CANN compiler RuntimeError.
    """
    return toolkit_op_supports(toolkit_path, "SwigluMxQuant", attrs=_CLAMPED_SWIGLU_MX_QUANT_ATTRS)


def supports_swiglu_mx_quant(toolkit_path: str | None = None) -> bool:
    """Return whether the active CANN toolkit supports clamped SwigluMxQuant fusion."""
    return _toolkit_supports_clamped_swiglu_mx_quant(
        toolkit_path if toolkit_path is not None else _active_toolkit_root()
    )


@cache
def swiglu_mx_quant(*, clamp_limit=10.0):
    """Build the built-in CANN contract for clamped SwiGLU + MXFP8 quantization."""
    return a5_op(
        "SwigluMxQuant",
        {
            # Mode 2 has no verified balanced partition on CANN 9.2.1.
            "dimension_maximums": {"rows": 128},
            "dimension_divisors": {"inner": ("gate_up", 2), "scale_groups": ("inner", 64)},
            "omitted_optional_inputs": ("group_index",),
            "output_storage_dtypes": {"mxscale": "uint8"},
            "fixed_attributes": {
                "activate_dim": -1,
                "activate_left": True,
                "axis": -1,
                "swiglu_mode": 2,
                "clamp_limit": float(clamp_limit),
                "glu_alpha": 1.0,
                "glu_bias": 0.0,
                "group_mode": 0,
                "dst_type": 36,  # CANN GE DT_FLOAT8_E4M3FN
                "round_mode": "rint",
                "scale_alg": 0,
                "max_dtype_value": 0.0,
            },
            "inputs": [["x", "bfloat16", ("rows", "gate_up")]],
            "outputs": [
                ["y", "float8_e4m3fn", ("rows", "inner")],
                ["mxscale", "float8_e8m0", ("rows", "scale_groups", 2)],
            ],
        },
        coarse={"vector": "*"},
        torch_attributes=(),
    )


def record_swiglu_mx_quant(capture, gate_up, *, clamp_limit=10.0):
    """Record a built-in CANN SwigluMxQuant node directly during Blade graph capture."""
    from bladert.graph.capture import UnsupportedNativeCapture

    if (
        not isinstance(gate_up, torch.Tensor)
        or gate_up.device.type != "npu"
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or not gate_up.is_contiguous()
        or not 1 <= gate_up.shape[0] <= 128
        or gate_up.shape[1] <= 0
        or gate_up.shape[1] % 128 != 0
    ):
        raise UnsupportedNativeCapture(
            "SwigluMxQuant requires a contiguous BF16 input of shape [1..128, 128*k]"
        )
    toolkit = _active_toolkit_root()
    if not _toolkit_supports_clamped_swiglu_mx_quant(toolkit):
        raise UnsupportedNativeCapture(
            f"SwigluMxQuant in CANN toolkit ({toolkit}) does not support clamped SwiGLU attributes"
        )
    operator = swiglu_mx_quant(clamp_limit=float(clamp_limit))
    try:
        quantized, scale = operator.capture_inputs(capture, (gate_up,))
    except RuntimeError as exc:
        if "CANN compile failed" in str(exc) or "tiling" in str(exc).lower():
            raise UnsupportedNativeCapture(
                f"SwigluMxQuant compilation is incompatible with the current CANN toolkit; falling back: {exc}"
            ) from exc
        raise
    return quantized, scale
