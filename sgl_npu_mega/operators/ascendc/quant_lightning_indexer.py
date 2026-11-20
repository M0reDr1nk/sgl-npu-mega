"""``quant_lightning_indexer`` — AscendC quant_lightning_indexer.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List, Optional

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("quant_lightning_indexer")
_KERNEL_NAME = "quant_lightning_indexer"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.QUANTLIGHTNINGINDEXER,
    kernel_type=KernelType.AscendC_MIX,
)

def _impl_quant_lightning_indexer(
    query: Tensor,
    key: Tensor,
    weights: Tensor,
    query_dequant_scale: Tensor,
    key_dequant_scale: Tensor,
    actual_seq_lengths_query: Tensor,
    actual_seq_lengths_key: Tensor,
    block_table: Tensor,
    sparse_count: int,
    sparse_mode: int,
) -> Tensor:
    """Capture-aware AscendC quant_lightning_indexer.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``quant_lightning_indexer`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        batch_size, s1_size, _, _ = query.shape
        n2_size = key.shape[2]

        sparse_indices = torch.empty(
            (batch_size, s1_size, n2_size, sparse_count),
            dtype=torch.int32,
            device=query.device,
        )
        opnode = OpNode.from_capture(
            op_name="quant_lightning_indexer",
            inputs=[
                query,
                key,
                weights,
                query_dequant_scale,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
            ],
            outputs=[sparse_indices],
            kernel_bundle=_kernel_bundle,
            attrs={
                'sparse_count': sparse_count,
                'sparse_mode': sparse_mode,
                'layout_query': "BSND",
                'layout_key' : "PA_BSND",
            }
        )
        ctx.record(opnode)
        return sparse_indices
    return blockrt_ops.quant_lightning_indexer(query, key, weights, query_dequant_scale, key_dequant_scale, 
        actual_seq_lengths_query, actual_seq_lengths_key, block_table, sparse_count, sparse_mode)