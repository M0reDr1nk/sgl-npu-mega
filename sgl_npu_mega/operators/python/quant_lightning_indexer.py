"""quant_lightning_indexer — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

QUANTLIGHTNINGINDEXER = OpType.register("QUANTLIGHTNINGINDEXER")


@register("mk_ascendc", op_type=QUANTLIGHTNINGINDEXER, kernel_type=KernelType.AscendC_MIX)
class QuantLightningIndexerOp(AscendCOp):
    schema = "quant_lightning_indexer(Tensor query, Tensor key, Tensor weights, Tensor query_dequant_scale, Tensor key_dequant_scale, Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_key, Tensor block_table, int sparse_count, int sparse_mode) -> Tensor"
    kernel = "quant_lightning_indexer"

    def capture(self, query: Tensor, key: Tensor, weights: Tensor, query_dequant_scale: Tensor, key_dequant_scale: Tensor, actual_seq_lengths_query: Tensor, actual_seq_lengths_key: Tensor, block_table: Tensor, sparse_count: int, sparse_mode: int,):
        batch_size, s1_size, _, _ = query.shape
        n2_size = key.shape[2]
        sparse_indices = torch.empty(
            (batch_size, s1_size, n2_size, sparse_count),
            dtype=torch.int32,
            device=query.device,
        )
        return CaptureResult(inputs=[query, key, weights, query_dequant_scale, key_dequant_scale, actual_seq_lengths_query, actual_seq_lengths_key, block_table], outputs=[sparse_indices], options={"attrs": {'sparse_count': sparse_count, 'sparse_mode': sparse_mode, 'layout_query': 'BSND', 'layout_key': 'PA_BSND'}})

    def eager(self, query: Tensor, key: Tensor, weights: Tensor, query_dequant_scale: Tensor, key_dequant_scale: Tensor, actual_seq_lengths_query: Tensor, actual_seq_lengths_key: Tensor, block_table: Tensor, sparse_count: int, sparse_mode: int,):
        return blockrt_ops.quant_lightning_indexer(query, key, weights, query_dequant_scale, key_dequant_scale, 
            actual_seq_lengths_query, actual_seq_lengths_key, block_table, sparse_count, sparse_mode)
