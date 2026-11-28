"""moe_init_routing — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MoeInitRouting = OpType.register("MoeInitRouting")


@register("mk_ascendc", op_type=MoeInitRouting, kernel_type=KernelType.AscendC_VEC)
class MoeInitRoutingOp(AscendCOp):
    schema = "moe_init_routing(Tensor x, Tensor expert_idx, Tensor expended_row_idx, Tensor sort_expert_and_token_count, int num_experts) -> (Tensor, Tensor)"
    kernel = "moe_init_routing_v3"

    def capture(self, x: Tensor, expert_idx: Tensor, expanded_row_idx: Tensor, sort_expert_and_token_count: Tensor, num_experts: int):
        num_tokens, hidden_size = x.shape
        top_k = expert_idx.shape[-1]
        total = num_tokens * top_k
        expanded_x = torch.empty(
            total, hidden_size, dtype=torch.float8_e4m3fn, device=x.device)
        scale_blocks = (hidden_size + 31) // 32
        scale_pairs = (scale_blocks + 1) // 2
        expanded_scale = torch.empty(
            total, scale_pairs, 2, dtype=torch.float8_e8m0fnu, device=x.device)
        return CaptureResult(inputs=[x, expert_idx, expanded_row_idx, sort_expert_and_token_count], outputs=[expanded_x, expanded_scale], options={"op_name": 'moe_init_routing_v3', "attrs": {'num_experts': int(num_experts)}})

    def eager(self, x: Tensor, expert_idx: Tensor, expanded_row_idx: Tensor, sort_expert_and_token_count: Tensor, num_experts: int):
        return blockrt_ops.moe_init_routing(
            x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
            int(num_experts))
