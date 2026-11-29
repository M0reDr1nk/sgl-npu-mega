"""argmax_v2 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ARGMAX = OpType.register("ARGMAX")


@register("mk_ascendc", op_type=ARGMAX, kernel_type=KernelType.AscendC_VEC)
class ArgmaxVOp(AscendCOp):
    schema = "argmax_v2(Tensor x, int dim=-1, int keepdim=0) -> Tensor"
    kernel = "tiled_arg_max_v2"
    kernel_object = "arg_max_v2"

    def capture(self, x: Tensor, dim: int = -1, keepdim: int = 0):
        out = torch.empty(
            x.shape[0], dtype=torch.int32, device=x.device,
        )
        return CaptureResult(inputs=[x], outputs=[out], options={"op_name": 'arg_max_v2', "attrs": {'dim': int(dim), 'keepdim': int(keepdim)}})

    def eager(self, x: Tensor, dim: int = -1, keepdim: int = 0):
        return blockrt_ops.argmax_v2(x, dim, keepdim)
