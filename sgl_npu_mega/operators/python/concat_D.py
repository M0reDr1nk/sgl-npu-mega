"""``concat_D`` — AscendC concat along the last dimension.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class ConcatDOp(AscendCOp):
    schema = "concat_D(Tensor x1, Tensor x2) -> Tensor"
    kernel = "concat_D"

    def capture(self, x1: Tensor, x2: Tensor):
        out = torch.empty(
            *x1.shape[:-1], x1.shape[-1] + x2.shape[-1],
            dtype=x1.dtype, device=x1.device,
        )
        return CaptureResult(inputs=[x1, x2], outputs=[out], options={"op_name": "concat_D_2d"})

    def eager(self, x1: Tensor, x2: Tensor):
        return blockrt_ops.concat_D(x1, x2)
