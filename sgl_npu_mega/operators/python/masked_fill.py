"""``masked_fill`` — AscendC where-ELSE scalar fill (mask ? value : x).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class MaskedFillOp(AscendCOp):
    schema = "masked_fill(Tensor x, Tensor mask, Tensor value) -> Tensor"
    kernel = "masked_fill"

    def capture(self, x: Tensor, mask: Tensor, value: Tensor):
        out = torch.empty_like(x)
        return CaptureResult(inputs=[x, mask, value], outputs=[out])

    def eager(self, x: Tensor, mask: Tensor, value: Tensor):
        return blockrt_ops.masked_fill(x, mask, value)
