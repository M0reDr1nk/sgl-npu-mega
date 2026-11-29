"""moe_gating_topk — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MOE_GATING_TOPK = OpType.register("MOE_GATING_TOPK")


@register("mk_ascendc", op_type=MOE_GATING_TOPK, kernel_type=KernelType.AscendC_VEC)
class MoeGatingTopkOp(AscendCOp):
    schema = "moe_gating_topk(Tensor x, Tensor bias, Tensor workspace, int k=8) -> (Tensor, Tensor, Tensor)"
    kernel = "moe_gating_topk"
    kernel_object = "moe_gating_topk", "moe_gating_topk"

    def capture(self, x: Tensor, bias: Tensor, workspace: Tensor, k: int = 8,):
        row, col = x.shape
        y = torch.empty(row, k, dtype=torch.float32, device=x.device)
        expert_idx = torch.empty(row, k, dtype=torch.int32, device=x.device)
        out = torch.empty(row, col, dtype=torch.float32, device=x.device)
        return CaptureResult(inputs=[x, bias, workspace], outputs=[y, expert_idx, out], options={"attrs": {'k': int(k)}})

    def eager(self, x: Tensor, bias: Tensor, workspace: Tensor, k: int = 8,):
        return blockrt_ops.moe_gating_topk(x, bias, workspace, int(k))
