"""``moe_compute_expert_tokens`` — AscendC per-expert token counter.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in eager
mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

UNKNOWN = OpType.register("UNKNOWN")

@register("mk_ascendc", op_type=UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeComputeExpertTokensOp(AscendCOp):
    schema = "moe_compute_expert_tokens(Tensor sorted_experts, int num_experts) -> Tensor"
    kernel = "mega_moe_compute_expert_tokens"
    kernel_object = "moe_compute_expert_tokens"

    def capture(self, sorted_experts: Tensor, num_experts: int):
        out = torch.empty(num_experts, dtype=torch.int32, device=sorted_experts.device)
        return CaptureResult(inputs=[sorted_experts], outputs=[out])

    def eager(self, sorted_experts: Tensor, num_experts: int):
        return blockrt_ops.moe_compute_expert_tokens(sorted_experts, num_experts)
