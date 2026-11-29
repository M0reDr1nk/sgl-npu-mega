"""matmul_mxfp8 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MATMULMXFP8 = OpType.register("MATMULMXFP8")


@register("mk_ascendc", op_type=MATMULMXFP8, kernel_type=KernelType.AscendC_CUBE)
class MatmulMxfpOp(AscendCOp):
    schema = "matmul_mxfp8(Tensor a, Tensor b, Tensor dequantScaleA, Tensor dequantScaleB, int total_tiles=-1) -> Tensor"
    kernel = "mega_matmul_mxfp8"
    kernel_object = "matmul_mxfp8"

    def capture(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, total_tiles: int = -1,):
        if A.ndim != 2 or B.ndim != 4:
            raise ValueError(f"A must be 2D and B must be 4D(nz). A.dim is ${A.ndim}, shape is ${A.shape}, B.dim is ${B.ndim}, shape is ${B.shape}")
        out = torch.empty((A.shape[0], B.shape[0] * B.shape[-1]), dtype=torch.float32, device=A.device)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(inputs=[A, B, dequantScaleA, dequantScaleB], outputs=[out], options={"attrs": attrs})

    def eager(self, A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, total_tiles: int = -1,):
        return blockrt_ops.matmul_mxfp8(A, B, dequantScaleA, dequantScaleB)
