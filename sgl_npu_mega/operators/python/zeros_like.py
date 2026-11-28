"""``zeros_like`` — AscendC out-of-place zeros_like.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class ZerosLikeOp(AscendCOp):
    schema = "zeros_like(Tensor x) -> Tensor"
    kernel = "zeros_like"

    def capture(self, x: Tensor):
        out = torch.zeros_like(x, dtype=x.dtype, device=x.device)
        return CaptureResult(inputs=[x], outputs=[out])

    def eager(self, x: Tensor):
        return blockrt_ops.zeros_like(x)
