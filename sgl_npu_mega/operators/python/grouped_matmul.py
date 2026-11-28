"""``grouped_matmul`` — AscendC grouped matmul.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in eager
mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

GROUPEDMATMUL = OpType.register("GROUPEDMATMUL")

@register("mk_ascendc", op_type=GROUPEDMATMUL, kernel_type=KernelType.AscendC_CUBE)
class GroupedMatmulOp(AscendCOp):
    schema = "grouped_matmul(Tensor x, Tensor weights, Tensor group_list) -> Tensor"
    kernel = "mega_grouped_matmul"
    kernel_object = "grouped_matmul"

    def capture(self, x: Tensor, weights: Tensor, group_list: Tensor):
        out = torch.empty(
            *x.shape[:-1], weights.shape[1],
            dtype=x.dtype, device=x.device,
        )
        return CaptureResult(inputs=[x], outputs=[out])

    def eager(self, x: Tensor, weights: Tensor, group_list: Tensor):
        return blockrt_ops.grouped_matmul(x, weights, group_list)
