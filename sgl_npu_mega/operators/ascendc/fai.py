"""``fai`` — AscendC Flash Attention inference (paged).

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
_KERNEL_O = kernel_object_path("fai")
_KERNEL_NAME = "mega_fai"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.FlashAttention,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_fai(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_tables: Tensor,
    q_seqlen: Tensor,
    kv_seqlen: Tensor,
    mask: Optional[Tensor] = None,
    block_size: int = 128,
    num_heads_in_tile: int = 16,
) -> Tensor:
    """Capture-aware AscendC fai (paged flash attention).

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_fai`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(q)
        opnode = OpNode.from_capture(
            op_name="tiled_fai",
            inputs=[q],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={
                'blockSize': block_size,
                'numHeadsInTile': num_heads_in_tile,
                'maskType': 0 if mask is None else 1,
            },
        )
        return ctx.record(opnode)

    return blockrt_ops.fai(
        q, k, v, block_tables, q_seqlen, kv_seqlen,
        mask, block_size, num_heads_in_tile)
