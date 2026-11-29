"""equal — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class EqualOp(AscendCOp):
    schema = "equal(Tensor x, int scalar) -> Tensor"
    kernel = "equal"

    def capture(self, x: Tensor, scalar: int):
        out = torch.zeros(x.shape[0], dtype=torch.uint8, device=x.device)
        return CaptureResult(inputs=[x], outputs=[out], options={"attrs": {'scalar_value': int(scalar)}})

    def eager(self, x: Tensor, scalar: int):
        return blockrt_ops.equal(x, scalar)
