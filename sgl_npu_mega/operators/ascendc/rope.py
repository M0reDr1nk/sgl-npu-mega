"""``rope`` — AscendC Rotary Position Embedding.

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
_KERNEL_O = kernel_object_path("rope")
_KERNEL_NAME = "mega_rope"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.Rope,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_rope(
    position: Tensor,
    query: Tensor,
    key: Tensor,
    cos_sin_cache: Tensor,
    head_size: int = 0,
    rotary_dim: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC rope.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_rope`` and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out_q = torch.empty_like(query)
        out_k = torch.empty_like(key)
        opnode = OpNode.from_capture(
            op_name="rope",
            inputs=[position, query, key, cos_sin_cache],
            outputs=[out_q, out_k],
            kernel_bundle=_kernel_bundle,
            attrs={
                'dtype': 1 if query.dtype == torch.bfloat16 else 0,
                'head_size': int(head_size),
                'rotary_dim': int(rotary_dim),
            },
        )
        return ctx.record(opnode)

    return blockrt_ops.rope(position, query, key, cos_sin_cache)
