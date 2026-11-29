"""moe_finalize_routing_v2 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

UNKNOWN = OpType.register("UNKNOWN")


@register("mk_ascendc", op_type=UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeFinalizeRoutingVOp(AscendCOp):
    schema = "moe_finalize_routing_v2(Tensor expanded_x, Tensor expanded_row_idx, Tensor skip1, Tensor skip2, Tensor bias, Tensor scales, Tensor expert_idx, Tensor user_ws, bool round_routed_before_skip=False) -> Tensor"
    kernel = "mega_moe_finalize_routing_v2"
    kernel_object = "moe_finalize_routing_v2"

    def capture(self, expanded_x: Tensor, expanded_row_idx: Tensor, skip1: Tensor, skip2: Tensor, bias: Tensor, scales: Tensor, expert_idx: Tensor, user_ws: Tensor, round_routed_before_skip: bool = False,):
        out = torch.empty(scales.size(0), expanded_x.size(-1),
                            dtype=expanded_x.dtype, device=expanded_x.device)
        return CaptureResult(inputs=[expanded_x, expanded_row_idx, skip1, skip2, bias, scales, expert_idx, user_ws], outputs=[out], options={"attrs": {'skip2_is_null': int(skip2.numel() == 0), 'bias_is_null': int(bias.numel() == 0), 'round_routed_before_skip': int(round_routed_before_skip)}})

    def eager(self, expanded_x: Tensor, expanded_row_idx: Tensor, skip1: Tensor, skip2: Tensor, bias: Tensor, scales: Tensor, expert_idx: Tensor, user_ws: Tensor, round_routed_before_skip: bool = False,):
        if round_routed_before_skip:
            # Eager execution can materialize the boundary directly; capture uses
            # the fused kernel so no extra graph node or zero skip buffer is needed.
            routed = blockrt_ops.moe_finalize_routing_v2(
                expanded_x, expanded_row_idx, torch.zeros_like(skip1),
                torch.zeros_like(skip2), bias, scales, expert_idx, user_ws)
            combined = routed.float()
            if skip1.numel():
                combined = combined + skip1.float()
            if skip2.numel():
                combined = combined + skip2.float()
            return combined.to(routed.dtype)
        return blockrt_ops.moe_finalize_routing_v2(
            expanded_x, expanded_row_idx, skip1, skip2,
            bias, scales, expert_idx, user_ws)
