"""``kv_quant_sparse_flash_attention`` AscendC kv_quant_sparse_flash_attention.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import Optional

import torch
from torch import Tensor

from blade.graph.constants import kernel_object_path
from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blade.graph.constants import kernel_object_path
_KERNEL_O = kernel_object_path("kv_quant_sparse_flash_attention")
_KERNEL_NAME = "kv_quant_sparse_flash_attention"
_kernel_bundle = KernelBundle(
    kernel_fn= _KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.KVQUANTSPARSEFLASHATTENTION,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_kv_quant_sparse_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    sparse_indices: Tensor,
    block_table: Tensor,
    actual_seq_lengths_query: Tensor,
    actual_seq_lengths_kv: Tensor,
    scale_value: float = 1.0,
    sparse_mode: int = 3,
    rope_head_dim: int = 64,
    contiguous_indices: bool = False,
) -> Tensor:
    """Capture-aware AscendC kv_quant_sparse_flash_attention.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``kv_quant_sparse_flash_attention`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """

    ctx = _get_capture_context()
    if ctx is not None:
        device = query.device
        output = torch.empty(
            (query.shape[0], query.shape[1], query.shape[2], query.shape[3]-rope_head_dim),
            dtype=query.dtype,
            device=device,
        )
        opnode = OpNode.from_capture(
            op_name=_KERNEL_NAME,
            inputs=[
                query,
                key,
                value,
                sparse_indices,
                block_table,
                actual_seq_lengths_query,
                actual_seq_lengths_kv,
            ],
            outputs=[output],
            kernel_bundle=_kernel_bundle,
            attrs={
                "layout_query": "BSND",
                "layout_kv": "PA_BSND",
                "sparse_mode": sparse_mode,
                "scale_value": scale_value,
                "contiguous_indices": int(contiguous_indices),
            },
        )
        ctx.record(opnode)
        return output
    if contiguous_indices:
        raise NotImplementedError("Contiguous SFA indices require DAG capture.")
    return blockrt_ops.kv_quant_sparse_flash_attention(query, key, value, sparse_indices, 
                block_table, actual_seq_lengths_query, actual_seq_lengths_kv, scale_value, sparse_mode, rope_head_dim)