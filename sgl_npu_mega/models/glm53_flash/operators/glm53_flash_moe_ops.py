"""GLM-5.3-Flash fused MXFP8 MLP helpers."""

import torch
from bladert.graph.capture import UnsupportedNativeCapture

from sgl_npu_mega.layers.quant_linear import mx_linear, mxfp8_projection, native_mx_linear_weights
from sgl_npu_mega.operators.native.swiglu_mx_quant import record_swiglu_mx_quant, supports_swiglu_mx_quant


def extract_glm53_flash_mx_mlp_weights(mlp):
    gate_up, down = getattr(mlp, "gate_up_proj", None), getattr(mlp, "down_proj", None)
    if getattr(mlp, "swiglu_limit", None) != 10.0 or gate_up is None or down is None or getattr(gate_up, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return None
    try:
        w_gu, s_gu = native_mx_linear_weights(gate_up)
        w_down, s_down = native_mx_linear_weights(down)
    except (AttributeError, ValueError):
        return None
    if w_gu.device != w_down.device or w_gu.shape[1] % 128 != 0 or w_down.shape[0] * 2 != w_gu.shape[1]:
        return None
    return (gate_up, down, gate_up.weight, gate_up.weight_scale_inv, down.weight, down.weight_scale_inv, w_gu, s_gu, w_down, s_down)


def forward_glm53_flash_fused_mx_mlp(capture, mlp, hidden, *, extracted=None, pre_quant=None):
    extracted = extract_glm53_flash_mx_mlp_weights(mlp) if extracted is None else extracted
    if extracted is None:
        return None
    gu_m, dn_m, w_gu_o, s_gu_o, w_dn_o, s_dn_o, w_gu, s_gu, w_dn, s_dn = extracted
    if (
        gu_m.weight is not w_gu_o or gu_m.weight_scale_inv is not s_gu_o or dn_m.weight is not w_dn_o or dn_m.weight_scale_inv is not s_dn_o
        or not isinstance(hidden, torch.Tensor) or hidden.device.type != "npu" or hidden.device != w_gu.device
        or hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or not 1 <= hidden.shape[0] <= 128
        or hidden.shape[1] != w_gu.shape[0] or not hidden.is_contiguous()
        or (pre_quant is None and not supports_swiglu_mx_quant())
    ):
        return None
    if pre_quant is not None:
        x_q, x_s = pre_quant
        if x_q.device != w_gu.device or x_s.device != w_gu.device or x_q.dtype != torch.float8_e4m3fn or x_q.shape != hidden.shape or x_s.shape != (hidden.shape[0], hidden.shape[1] // 64, 2):
            return None
        gate_up = mxfp8_projection(x_q, w_gu, x_s, s_gu, torch.bfloat16)
    else:
        gate_up = mx_linear(hidden, w_gu, s_gu)
    try:
        act_q, act_s = record_swiglu_mx_quant(capture, gate_up, clamp_limit=float(mlp.swiglu_limit))
    except UnsupportedNativeCapture:
        if callable(act_fn := getattr(mlp, "act_fn", None)):
            return mx_linear(act_fn(gate_up), w_dn, s_dn)
        raise
    return mxfp8_projection(act_q, w_dn, act_s, s_dn, torch.bfloat16)
