"""reshape_and_cache_nd — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

Reshape = OpType.register("Reshape")


@register("mk_ascendc", op_type=Reshape, kernel_type=KernelType.AscendC_VEC)
class ReshapeAndCacheNdOp(AscendCOp):
    schema = "reshape_and_cache_nd(Tensor keyIn, Tensor valueIn, Tensor keyCache, Tensor valueCache, Tensor slotMapping, int kv_heads, int head_dim) -> (Tensor, Tensor)"
    kernel = "mega_reshape_and_cache_nd"
    kernel_object = "reshape_and_cache_nd"

    def capture(self, keyIn: Tensor, valueIn: Tensor, keyCache: Tensor, valueCache: Tensor, slotMapping: Tensor, kv_heads: int, head_dim: int,):
        out_k = torch.empty_like(keyCache)
        out_v = torch.empty_like(valueCache)
        return CaptureResult(inputs=[keyIn, valueIn, keyCache, valueCache, slotMapping], outputs=[out_k, out_v], options={"attrs": {'kv_heads': kv_heads, 'head_dim': head_dim}})

    def eager(self, keyIn: Tensor, valueIn: Tensor, keyCache: Tensor, valueCache: Tensor, slotMapping: Tensor, kv_heads: int, head_dim: int,):
        return blockrt_ops.reshape_and_cache_nd(
            keyIn, valueIn, keyCache, valueCache, slotMapping, kv_heads, head_dim)
