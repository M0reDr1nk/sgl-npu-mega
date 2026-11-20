"""``moe_gating_topk_softmax`` — AscendC MoE gating with top-k softmax.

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
_KERNEL_O = kernel_object_path("moe_gating_topk_softmax")
_KERNEL_NAME = "mega_moe_gating_topk_softmax"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_gating_topk_softmax(
    gating: Tensor, k: int = 8,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Capture-aware AscendC moe_gating_topk_softmax.

    Returns ``(output, sorted_experts, sorted_scales)``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        tokens = gating.shape[0]
        out = torch.empty(tokens * k, dtype=gating.dtype, device=gating.device)
        indices = torch.empty(tokens, k, dtype=torch.int32, device=gating.device)
        source_rows = torch.empty(tokens, k, dtype=torch.int32, device=gating.device)
        opnode = OpNode.from_capture(
            op_name="moe_gating_topk_softmax",
            inputs=[gating],
            outputs=[out, indices, source_rows],
            kernel_bundle=_kernel_bundle,
            attrs={'k': k},
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_gating_topk_softmax(gating, k)
