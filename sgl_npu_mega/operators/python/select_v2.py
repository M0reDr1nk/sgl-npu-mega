"""``select_v2`` — AscendC where (cond ? true_val : false_val), row-broadcast.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class SelectVOp(AscendCOp):
    schema = "select_v2(Tensor cond, Tensor true_val, Tensor false_val) -> Tensor"
    kernel = "select_v2"

    def capture(self, cond: Tensor, true_val: Tensor, false_val: Tensor):
        inner = true_val.shape[-1]
        out = torch.empty(
            (cond.shape[0], inner), dtype=true_val.dtype, device=cond.device,
        )
        return CaptureResult(inputs=[cond, true_val, false_val], outputs=[out])

    def eager(self, cond: Tensor, true_val: Tensor, false_val: Tensor):
        return blockrt_ops.select_v2(cond, true_val, false_val)
