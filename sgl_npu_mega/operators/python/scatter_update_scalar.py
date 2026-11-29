"""scatter_update_scalar — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

SCATTERUPDATE = OpType.register("SCATTERUPDATE")


@register("mk_ascendc", op_type=SCATTERUPDATE, kernel_type=KernelType.AscendC_VEC)
class ScatterUpdateScalarOp(AscendCOp):
    schema = "scatter_update_scalar(Tensor data, int index, Tensor updates) -> (Tensor)"
    kernel = "scatter_update_scalar"

    def capture(self, Data: Tensor, index: int, Updates: Tensor):
        y = torch.empty_like(Data).set_(Data.untyped_storage()).reshape(Data.shape)
        return CaptureResult(inputs=[Data, Updates], outputs=[y], options={"attrs": {'index': int(index)}})

    def eager(self, Data: Tensor, index: int, Updates: Tensor):
        return blockrt_ops.scatter_update_scalar(Data, int(index), Updates)
