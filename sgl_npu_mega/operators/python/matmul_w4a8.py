"""matmul_w4a8 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MATMULW4A8 = OpType.register("MATMULW4A8")


@register("mk_ascendc", op_type=MATMULW4A8, kernel_type=KernelType.AscendC_CUBE)
class MatmulWAOp(AscendCOp):
    schema = "matmul_w4a8(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, bool upGate=False) -> Tensor"
    kernel = "matmul_w4a8"
    kernel_object = "matmulA5_w4a8"

    def capture(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, upGate:bool = False):
        if A.ndim != 2 or B.ndim != 4:
            raise ValueError("A must be 2D and B must be 4D(nz).")
        if upGate:
            out = torch.empty(
                (A.shape[0], B.shape[1] * B.shape[2] * 2),
                dtype=torch.bfloat16,
                device=A.device,
            )
        else:
            out = torch.empty(
                (A.shape[0], B.shape[1] * B.shape[2]),
                dtype=torch.bfloat16,
                device=A.device,
            )
        return CaptureResult(inputs=[A, B, dequantScaleA, dequantScaleB], outputs=[out], options={"op_name": 'matmulA5_w4a8'})

    def eager(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, upGate:bool = False):
        return blockrt_ops.matmul_w4a8(A, B, dequantScaleA, dequantScaleB)
