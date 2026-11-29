"""moe_gating_topk_softmax — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

UNKNOWN = OpType.register("UNKNOWN")


@register("mk_ascendc", op_type=UNKNOWN, kernel_type=KernelType.AscendC_VEC)
class MoeGatingTopkSoftmaxOp(AscendCOp):
    schema = "moe_gating_topk_softmax(Tensor gating, int k=8) -> (Tensor, Tensor, Tensor)"
    kernel = "mega_moe_gating_topk_softmax"
    kernel_object = "moe_gating_topk_softmax"

    def capture(self, gating: Tensor, k: int = 8,):
        tokens = gating.shape[0]
        out = torch.empty(tokens * k, dtype=gating.dtype, device=gating.device)
        indices = torch.empty(tokens, k, dtype=torch.int32, device=gating.device)
        source_rows = torch.empty(tokens, k, dtype=torch.int32, device=gating.device)
        return CaptureResult(inputs=[gating], outputs=[out, indices, source_rows], options={"attrs": {'k': k}})

    def eager(self, gating: Tensor, k: int = 8,):
        return blockrt_ops.moe_gating_topk_softmax(gating, k)
