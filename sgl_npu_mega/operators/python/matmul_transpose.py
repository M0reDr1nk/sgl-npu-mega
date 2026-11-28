"""``matmul_transpose`` — AscendC batched matmul (B, K, N) with transpose.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in eager
mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

MATMULTRANSPOSE = OpType.register("MATMULTRANSPOSE")

@register("mk_ascendc", op_type=MATMULTRANSPOSE, kernel_type=KernelType.AscendC_CUBE)
class MatmulTransposeOp(AscendCOp):
    schema = "matmul_transpose(Tensor a, Tensor b) -> Tensor"
    kernel = "mega_matmul_transpose"
    kernel_object = "matmul_transpose"

    def _preflight(self, A: Tensor, B: Tensor) -> None:
        """Rank/shape checks that eager mode used to run as well."""
        if A.ndim != 3 or B.ndim != 3:
            raise ValueError(
                f"AscendC matmul_transpose expects two 3D input, got {A.ndim}D and {B.ndim}D"
            )
        if A.shape[1:] != B.shape[:2]:
            raise ValueError(
                "AscendC matmul_transpose expects A.shape[1:] == B.shape[:2], "
                f"got {A.shape[1:]} and {B.shape[:2]}"
            )

    def capture(self, A: Tensor, B: Tensor):
        self._preflight(A, B)
        Y = torch.empty(*A.shape[:2], B.shape[-1], dtype=A.dtype, device=A.device)
        return CaptureResult(inputs=[A, B], outputs=[Y])

    def eager(self, A: Tensor, B: Tensor):
        self._preflight(A, B)
        return blockrt_ops.matmul_transpose(A, B)
