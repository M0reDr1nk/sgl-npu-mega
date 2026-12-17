"""Capture-only GLM-5.3-Flash Target Verify convolution, recurrence and gated O-Norm."""

import logging
from functools import cache

import torch
from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.paths import resolve_operator_home

from ._payload import ASCENDC_OPS


@register("mk_ascendc", op_type=OpType.register("KDA_CONV_RECURRENT_ONORM"), kernel_type=KernelType.AscendC_VEC)
class KdaConvRecurrentOnormOp(AscendCOp):
    """Record both cache reads and aliased writes for StaticSession."""

    kernel = "kda_conv_recurrent_onorm"
    # Capture only returns aliases. The recorded AIV node performs the writes
    # at replay, so the Torch call itself must not declare eager mutations.
    schema = (
        "kda_conv_recurrent_onorm(Tensor qkv, Tensor beta, Tensor gate, Tensor g, Tensor weight, "
        "Tensor norm, Tensor a_log, Tensor bias, Tensor slots, Tensor accepted, Tensor bounds, "
        "Tensor indices, Tensor invalid, Tensor(a) conv, Tensor(b) state) -> (Tensor, Tensor(a), Tensor(b))"
    )

    def capture(self, qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds,
                indices, invalid, conv, state, *source) -> CaptureResult:
        # BladeRT excludes output IDs when creating graph roots. As in its
        # native tiled ops, detach gives each write a new graph ID while
        # preserving the input's storage, layer offset and external address.
        return CaptureResult(
            inputs=[qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds, indices, invalid, conv, state, *source],
            outputs=[torch.empty(gate.shape, dtype=gate.dtype, device=gate.device), conv.detach(), state.detach()],
            options={"attrs": {"beta_fp32": int(beta.dtype == torch.float32)}},
        )

    def eager(self, *args):
        raise NotImplementedError("kda_conv_recurrent_onorm is capture-only")


@register("mk_ascendc", op_type=OpType.register("KDA_CONV_RECURRENT_ONORM_DIRECT"), kernel_type=KernelType.AscendC_VEC)
class KdaConvRecurrentOnormDirectOp(KdaConvRecurrentOnormOp):
    """Read committed state while keeping the original two aliased writes."""

    kernel = "kda_conv_recurrent_onorm_direct"
    schema = (
        "kda_conv_recurrent_onorm_direct(Tensor qkv, Tensor beta, Tensor gate, Tensor g, Tensor weight, "
        "Tensor norm, Tensor a_log, Tensor bias, Tensor slots, Tensor accepted, Tensor bounds, Tensor indices, "
        "Tensor invalid, Tensor(a) conv, Tensor(b) state, Tensor temporal, Tensor source_slots) "
        "-> (Tensor, Tensor(a), Tensor(b))"
    )


@cache
def _available(kernel="kda_conv_recurrent_onorm"):
    if ASCENDC_OPS is None or not (resolve_operator_home() / "kernels" / f"{kernel}.o").is_file():
        logging.getLogger(__name__).warning("GLM-5.3-Flash %s payload missing, using the available Verify path", kernel)
        return False
    return True


def kda_direct_payload_available():
    return _available("kda_conv_recurrent_onorm_direct")


def _supported(inputs):
    qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds, indices, invalid, conv, state = inputs
    tokens, batch = qkv.shape[0], slots.numel()
    if batch < 1 or tokens % batch or (width := tokens // batch) not in (4, 6, 8):
        return False
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32
    specs = (
        (qkv, bf, (tokens, 3072)), (beta, beta.dtype, (tokens, 8)),
        (gate, bf, (tokens, 8, 128)), (g, bf, (tokens, 8, 128)),
        (weight, bf, (4, 3072)), (norm, bf, (128,)), (a_log, fp, (8,)), (bias, fp, (1024,)),
        (slots, torch.int64, (batch,)), (accepted, i32, (batch,)), (bounds, i32, (batch + 1,)),
        (indices, i32, (tokens,)), (invalid, torch.bool, (batch,)),
        (conv, bf, (conv.shape[0], width + 2, 3072)), (state, fp, (state.shape[0], 8, 128, 128)),
    )
    return beta.dtype in (bf, fp) and state.shape[0] >= tokens and conv.shape[0] > 0 and all(
        isinstance(x, torch.Tensor) and x.device == qkv.device and x.dtype == dtype and x.shape == shape and x.is_contiguous()
        for x, dtype, shape in specs
    )


def try_kda_conv_recurrent_onorm(capture, qkv, beta, gate, g, *params, source=None):
    if capture is None or qkv.device.type != "npu":
        return None
    if not (_available() if source is None else kda_direct_payload_available()):
        return None
    tokens = qkv.shape[0]
    if not all(x.is_contiguous() and x.numel() == tokens * size for x, size in ((beta, 8), (gate, 1024), (g, 1024))):
        return None
    inputs = (qkv, beta.view(tokens, 8), gate.view(tokens, 8, 128), g.view(tokens, 8, 128), *params)
    if not _supported(inputs):
        return None
    if source is None:
        normed, conv_ref, state_ref = torch.ops.mk_ascendc.kda_conv_recurrent_onorm(*inputs)
    else:
        temporal, source_slots = source
        if (
            temporal.ndim != 4 or temporal.shape[1:] != (8, 128, 128) or not temporal.shape[0]
            or temporal.dtype != torch.float32 or not temporal.is_contiguous() or temporal.device != qkv.device
            or source_slots is None or source_slots.shape != inputs[8].shape or source_slots.dtype != torch.int64
            or not source_slots.is_contiguous() or source_slots.device != qkv.device
        ):
            return None
        normed, conv_ref, state_ref = torch.ops.mk_ascendc.kda_conv_recurrent_onorm_direct(*inputs, temporal, source_slots)
    capture.retain_output(conv_ref)
    capture.retain_output(state_ref)
    return normed
