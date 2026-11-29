"""swiglu — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

SWIGLU = OpType.register("SWIGLU")


@register("mk_ascendc", op_type=SWIGLU, kernel_type=KernelType.AscendC_VEC)
class SwigluOp(AscendCOp):
    schema = "swiglu(Tensor x, int dim=-1) -> Tensor"
    kernel = "swiglu_forward"
    kernel_object = "swiglu"

    def capture(self, x: Tensor, dim: int = -1):
        out = torch.empty(*x.shape[:-1], x.shape[-1] // 2,
                          dtype=x.dtype, device=x.device)
        # swiglu_forward_2d reads cumulative int32 row boundaries. An
        # uninitialized tensor or int64 dtype can produce corrupt row ranges.
        groupList = torch.arange(
            1,
            x.shape[0] + 1,
            dtype=torch.int32,
            device=x.device,
        )
        return CaptureResult(inputs=[x, groupList], outputs=[out], options={"op_name": 'swiglu_forward_2d'})

    def eager(self, x: Tensor, dim: int = -1):
        return blockrt_ops.swiglu(x, dim)
