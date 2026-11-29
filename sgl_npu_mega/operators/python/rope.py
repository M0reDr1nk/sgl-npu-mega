"""rope — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

Rope = OpType.register("Rope")


@register("mk_ascendc", op_type=Rope, kernel_type=KernelType.AscendC_VEC)
class RopeOp(AscendCOp):
    schema = "rope(Tensor position, Tensor query, Tensor key, Tensor cos_sin_cache, int head_size=0, int rotary_dim=0) -> (Tensor, Tensor)"
    kernel = "mega_rope"
    kernel_object = "rope"

    def capture(self, position: Tensor, query: Tensor, key: Tensor, cos_sin_cache: Tensor, head_size: int = 0, rotary_dim: int = 0,):
        out_q = torch.empty_like(query)
        out_k = torch.empty_like(key)
        return CaptureResult(inputs=[position, query, key, cos_sin_cache], outputs=[out_q, out_k], options={"attrs": {'dtype': 1 if query.dtype == torch.bfloat16 else 0, 'head_size': int(head_size), 'rotary_dim': int(rotary_dim)}})

    def eager(self, position: Tensor, query: Tensor, key: Tensor, cos_sin_cache: Tensor, head_size: int = 0, rotary_dim: int = 0,):
        return blockrt_ops.rope(position, query, key, cos_sin_cache)
