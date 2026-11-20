"""``reshape_and_cache_nd`` — AscendC reshape KV cache (ND).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List, Tuple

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
_KERNEL_O = kernel_object_path("reshape_and_cache_nd")
_KERNEL_NAME = "mega_reshape_and_cache_nd"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.Reshape,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_reshape_and_cache_nd(
    keyIn: Tensor,
    valueIn: Tensor,
    keyCache: Tensor,
    valueCache: Tensor,
    slotMapping: Tensor,
    kv_heads: int,
    head_dim: int,
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC reshape_and_cache_nd.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs for keyCache and valueCache.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out_k = torch.empty_like(keyCache)
        out_v = torch.empty_like(valueCache)
        opnode = OpNode.from_capture(
            op_name="reshape_and_cache_nd",
            inputs=[keyIn, valueIn, keyCache, valueCache, slotMapping],
            outputs=[out_k, out_v],
            kernel_bundle=_kernel_bundle,
            attrs={'kv_heads': kv_heads, 'head_dim': head_dim},
        )
        return ctx.record(opnode)

    return blockrt_ops.reshape_and_cache_nd(
        keyIn, valueIn, keyCache, valueCache, slotMapping, kv_heads, head_dim)
