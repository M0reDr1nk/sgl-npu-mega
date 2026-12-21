"""``moe_init_routing`` — AscendC expert routing for small static A5 captures.

The kernel ranks every route (token, top-k slot) by expert id, scatters the
already MX-quantized activation and E8M0 scale rows, and emits the token-major
inverse map plus per-expert token counts. ``try_direct_route`` is the capture
entry point: it narrows the operator to the small-batch window where direct
ranking beats the generic SDK routing, and falls back otherwise. When the
window is hit but the payload is missing, it warns once and falls back — the
service keeps running, but the fallback must not be invisible.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS

logger = logging.getLogger(__name__)

_ROUTING = OpType.register("MOE_INIT_ROUTING")

# Direct ranking is quadratic in the route count; keep the fallback window.
DIRECT_ROUTE_MAX_ROUTES = 128
_DIRECT_ROUTE_GROUP = 4
_DIRECT_ROUTE_DMA_ALIGN = 32

#: One warning per process: the check runs on every MoE layer of every step.
_payload_warning_emitted = False


@register("mk_ascendc", op_type=_ROUTING, kernel_type=KernelType.AscendC_VEC)
class MoeInitRoutingOp(AscendCOp):
    """Expert-sort MX-quantized activations and emit routing metadata."""

    schema = (
        "moe_init_routing(Tensor x, Tensor scale, Tensor expert_ids, "
        "int num_experts, int blocks) -> (Tensor, Tensor, Tensor, Tensor)"
    )
    kernel = "moe_init_routing"

    def capture(
        self,
        x: Tensor,
        scale: Tensor,
        expert_ids: Tensor,
        num_experts: int,
        blocks: int,
    ) -> CaptureResult:
        """Allocate the expert-sorted activation, scale, inverse and count outputs."""
        routes = x.shape[0] * expert_ids.shape[1]
        expanded_x = torch.empty(
            (routes, x.shape[1]), dtype=x.dtype, device=x.device
        )
        expanded_scale = torch.empty(
            (routes, *scale.shape[1:]), dtype=scale.dtype, device=x.device
        )
        expanded_row_idx = torch.empty(
            (routes,), dtype=torch.int32, device=x.device
        )
        expert_counts = torch.empty(
            (num_experts,), dtype=torch.int64, device=x.device
        )
        return CaptureResult(
            inputs=[x, scale, expert_ids],
            outputs=[expanded_x, expanded_scale, expanded_row_idx, expert_counts],
            options={
                "attrs": {"num_experts": int(num_experts), "blocks": int(blocks)}
            },
        )

    def eager(  # pylint: disable=unused-argument
        self,
        x: Tensor,
        scale: Tensor,
        expert_ids: Tensor,
        num_experts: int,
        blocks: int,
    ):
        """Reject eager calls; the model only records this op under capture."""
        raise NotImplementedError(
            "moe_init_routing is capture-only; "
            "eager MoE routing uses npu_moe_init_routing_v2"
        )


def _within_direct_window(
    hidden: Tensor, expert_ids: Tensor, experts: int, capture
) -> bool:
    """Whether the direct kernel covers this routing shape during capture."""
    if capture is None or not getattr(capture, "_release_intermediate_storage", False):
        return False
    if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
        return False
    if not hidden.is_contiguous() or hidden.ndim != 2:
        return False
    if (
        expert_ids.dtype != torch.int32
        or expert_ids.ndim != 2
        or not expert_ids.is_contiguous()
        or expert_ids.device != hidden.device
        or expert_ids.shape[0] != hidden.shape[0]
    ):
        return False
    rows, width = hidden.shape
    topk = expert_ids.shape[1]
    routes = rows * topk
    return (
        0 < routes <= DIRECT_ROUTE_MAX_ROUTES
        and routes % (_DIRECT_ROUTE_DMA_ALIGN // 4) == 0
        and width % 1024 == 0
        and experts > 0
        and experts % _DIRECT_ROUTE_GROUP == 0
    )


def _vector_blocks(device) -> int:
    """Number of AIV lanes used as repeated tiles."""
    try:
        from sgl_npu_mega.operators.collectives.provider import (  # pylint: disable=import-outside-toplevel
            _vector_core_count,
        )

        return max(1, int(_vector_core_count(device.index)))
    except Exception:  # pylint: disable=broad-exception-caught
        return 1


def _warn_missing_payload() -> None:
    """Make an eligible-but-fallen-back direct route visible once per process."""
    global _payload_warning_emitted

    if _payload_warning_emitted:
        return
    _payload_warning_emitted = True
    logger.warning(
        "AscendC direct routing was eligible but the operator payload is "
        "missing; using the generic SDK routing for the rest of this process. "
        "Install the platform wheel or rebuild with scripts/build.sh to get "
        "the direct path."
    )


def try_direct_route(
    hidden: Tensor, expert_ids: Tensor, experts: int, capture
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Route through the AscendC kernel, or return ``None`` to use the SDK path."""
    if not _within_direct_window(hidden, expert_ids, experts, capture):
        return None

    if ASCENDC_OPS is None:
        _warn_missing_payload()
        return None

    import torch_npu  # pylint: disable=import-outside-toplevel

    blocks = _vector_blocks(hidden.device)
    rows, width = hidden.shape
    try:
        quant, scale = torch_npu.npu_dynamic_mx_quant(
            hidden, dst_type=torch.float8_e4m3fn, scale_alg=1
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "AscendC direct routing quant failed (%s: %s); falling back to SDK",
            type(exc).__name__,
            exc,
        )
        return None
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    # The SDK returns the MX scale as packed bytes; the kernel and the
    # downstream grouped matmul both consume [rows, width/64, 2].
    scale = scale.reshape(rows, width // 64, 2)
    # Do not swallow exceptions after npu_dynamic_mx_quant mutates `capture`,
    # otherwise a failed AscendC dispatch leaves an orphan quant node in the DAG.
    expanded, expanded_scale, inverse, counts = torch.ops.mk_ascendc.moe_init_routing(
        quant, scale, expert_ids, int(experts), blocks
    )
    # FinalizeRouting consumes the SIMT-written inverse map later; keep its
    # storage from being released as an ordinary intermediate.
    capture.retain_output(inverse)
    return expanded, inverse, counts, expanded_scale.view(torch.float8_e8m0fnu)
