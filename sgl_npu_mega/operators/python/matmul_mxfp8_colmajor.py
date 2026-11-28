"""matmul_mxfp8_colmajor — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MATMULMXFP8TRANSB = OpType.register("MATMULMXFP8TRANSB")


@register("mk_ascendc", op_type=MATMULMXFP8TRANSB, kernel_type=KernelType.AscendC_CUBE)
class MatmulMxfpColmajorOp(AscendCOp):
    schema = "matmul_mxfp8_colmajor(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, int total_tiles=-1) -> Tensor"
    kernel = "mega_matmulA5_fp8_2d"
    kernel_object = "matmulA5_fp8_2d"

    def capture(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, total_tiles: int = -1,):
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("A and B must be 2D.")
        if A.shape[1] != B.shape[1]:
            raise ValueError("A.shape[1] must be equal to B.shape[1].")
        out = torch.empty((A.shape[0], B.shape[0]), dtype=torch.bfloat16, device=A.device)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(inputs=[A, B, dequantScaleA, dequantScaleB], outputs=[out], options={"op_name": 'matmulA5_fp8_transB', "attrs": attrs})

    def eager(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, total_tiles: int = -1,):
        return blockrt_ops.matmul_mxfp8_colmajor(A, B, dequantScaleA, dequantScaleB)
