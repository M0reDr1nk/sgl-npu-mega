"""fai — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

from typing import Optional

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

FlashAttention = OpType.register("FlashAttention")


@register("mk_ascendc", op_type=FlashAttention, kernel_type=KernelType.AscendC_CUBE)
class FaiOp(AscendCOp):
    schema = "fai(Tensor q, Tensor k, Tensor v, Tensor block_tables, Tensor q_seqlen, Tensor kv_seqlen, Tensor? mask=None, int block_size=128, int num_heads_in_tile=16) -> Tensor"
    kernel = "mega_fai"
    kernel_object = "fai"

    def capture(self, q: Tensor, k: Tensor, v: Tensor, block_tables: Tensor, q_seqlen: Tensor, kv_seqlen: Tensor, mask: Optional[Tensor] = None, block_size: int = 128, num_heads_in_tile: int = 16,):
        out = torch.empty_like(q)
        return CaptureResult(inputs=[q], outputs=[out], options={"op_name": 'tiled_fai', "attrs": {'blockSize': block_size, 'numHeadsInTile': num_heads_in_tile, 'maskType': 0 if mask is None else 1}})

    def eager(self, q: Tensor, k: Tensor, v: Tensor, block_tables: Tensor, q_seqlen: Tensor, kv_seqlen: Tensor, mask: Optional[Tensor] = None, block_size: int = 128, num_heads_in_tile: int = 16,):
        return blockrt_ops.fai(
            q, k, v, block_tables, q_seqlen, kv_seqlen,
            mask, block_size, num_heads_in_tile)
