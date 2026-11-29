"""scatter_update — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

SCATTERUPDATE = OpType.register("SCATTERUPDATE")


@register("mk_ascendc", op_type=SCATTERUPDATE, kernel_type=KernelType.AscendC_VEC)
class ScatterUpdateOp(AscendCOp):
    schema = "scatter_update(Tensor data, Tensor indices, Tensor updates, int tile_num=-1) -> (Tensor)"
    kernel = "mega_scatter_update"
    kernel_object = "scatter_update"

    def capture(self, Data: Tensor, Indices: Tensor, Updates: Tensor, tile_num: int = -1):
        y = Data.detach().as_strided(Data.shape, Data.stride())
        return CaptureResult(inputs=[Data, Indices, Updates], outputs=[y], options={"attrs": {'tile_num': int(tile_num)}})

    def eager(self, Data: Tensor, Indices: Tensor, Updates: Tensor, tile_num: int = -1):
        return blockrt_ops.scatter_update(Data, Indices, Updates)
