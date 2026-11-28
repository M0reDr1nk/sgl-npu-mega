"""``gather_v2`` — AscendC gather_v2 look-up.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in eager
mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")

@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class GatherV2Op(AscendCOp):
    schema = "gather_v2(Tensor weight, Tensor indices) -> Tensor"
    kernel = "gather_v2"
    kernel_object = "gather_v2"

    def capture(self, weight: Tensor, indices: Tensor):
        out = torch.empty(
            *indices.shape, weight.shape[-1],
            dtype=weight.dtype, device=weight.device,
        )
        return CaptureResult(inputs=[weight, indices], outputs=[out])

    def eager(self, weight: Tensor, indices: Tensor):
        return blockrt_ops.gather_v2(weight, indices)
