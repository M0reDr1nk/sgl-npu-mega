"""matmul_colmajor — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import math

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MATMUL = OpType.register("MATMUL")


@register("mk_ascendc", op_type=MATMUL, kernel_type=KernelType.AscendC_CUBE)
class MatmulColmajorOp(AscendCOp):
    schema = "matmul_colmajor(Tensor x, Tensor y, int rankSize, int total_tiles=-1) -> Tensor"
    kernel = "tiled_matmul_columnmajorA5"
    kernel_object = "matmulA5"

    def capture(self, A: torch.Tensor, B: torch.Tensor, rankSize: int, total_tiles: int = -1):
        if A.ndim == 1:
            M = A.shape[0]
            K = 1
        else:
            M, K = math.prod(A.shape[:-1]), A.shape[-1]
        N = B.shape[0]
        out = torch.empty((M, B.shape[0]), dtype=A.dtype, device=A.device)
        if K != B.shape:
            assert K == B.shape[1]
        if not A.is_contiguous():
            raise RuntimeError(
                "matmul capture requires a contiguous A: the kernel reads it as "
                f"[{M}, {K}], got shape={tuple(A.shape)} strides={tuple(A.stride())}"
            )
        shape_overrides = (
            {0: [int(M), int(K)]} if tuple(A.shape) != (int(M), int(K)) else None
        )
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(
            inputs=[A, B],
            outputs=[out],
            options={
                "op_name": "matmul_lmheadA5",
                "attrs": attrs,
                "input_shape_overrides": shape_overrides,
            },
        )

    def eager(self, A: torch.Tensor, B: torch.Tensor, rankSize: int, total_tiles: int = -1):
        return blockrt_ops.matmul(A, B)
