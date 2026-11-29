"""moe_sort_expertidx_and_token_count — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MoeInitRouting = OpType.register("MoeInitRouting")


@register("mk_ascendc", op_type=MoeInitRouting, kernel_type=KernelType.AscendC_VEC)
class MoeSortExpertidxAndTokenCountOp(AscendCOp):
    schema = "moe_sort_expertidx_and_token_count(Tensor expert_idx, int num_experts) -> (Tensor, Tensor, Tensor, Tensor)"
    kernel = "moe_sort_expertidx_and_token_count"

    def capture(self, expert_idx: Tensor, num_experts: int):
        num_tokens = expert_idx.shape[0]
        top_k = expert_idx.shape[-1]
        total = num_tokens * top_k
        aligned_total = ((total + 7) // 8) * 8
        aligned_experts = ((num_experts + 7) // 8) * 8
        sort_expert_and_token_count = torch.empty(
            aligned_total * 2 + aligned_experts + 1,
            dtype=torch.int32, device=expert_idx.device)
        expanded_row_idx = torch.empty(
            total, dtype = torch.int32, device=expert_idx.device)
        local_expert_cumsum = torch.empty(
            num_experts, dtype = torch.int64, device=expert_idx.device)
        active_experts = torch.empty(
            num_experts + 1, dtype=torch.int32, device=expert_idx.device)
        return CaptureResult(inputs=[expert_idx], outputs=[sort_expert_and_token_count, expanded_row_idx, local_expert_cumsum, active_experts], options={"attrs": {'num_experts': int(num_experts)}})

    def eager(self, expert_idx: Tensor, num_experts: int):
        return blockrt_ops.moe_sort_expertidx_and_token_count(
            expert_idx, int(num_experts))
