"""``moe_init_routing`` — AscendC MoE initial routing (gather).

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
_KERNEL_O = kernel_object_path("moe_sort_expertidx_and_token_count")
_KERNEL_NAME = "moe_sort_expertidx_and_token_count"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MoeInitRouting,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_sort_expertidx_and_token_count(
    expert_idx: Tensor, num_experts: int
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Capture-aware AscendC moe_sort_expertidx_and_token_count.

    Returns ``(sort_scratch, expanded_row_idx, local_expert_cumsum,
    active_experts)``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        num_tokens = expert_idx.shape[0]
        top_k = expert_idx.shape[-1]
        total = num_tokens * top_k
        aligned_total = ((total + 7) // 8) * 8
        aligned_experts = ((num_experts + 7) // 8) * 8
        sort_expert_and_token_count = torch.empty(
            aligned_total * 2 + aligned_experts + 1,
            dtype=torch.int32, device=expert_idx.device)
        expanded_row_idx = torch.empty(
            total, dtype = torch.int32, device=expert_idx.device)
        local_expert_cumsum = torch.empty(
            num_experts, dtype = torch.int64, device=expert_idx.device)
        active_experts = torch.empty(
            num_experts + 1, dtype=torch.int32, device=expert_idx.device)

        opnode = OpNode.from_capture(
            op_name="moe_sort_expertidx_and_token_count",
            inputs=[expert_idx],
            outputs=[sort_expert_and_token_count, expanded_row_idx, local_expert_cumsum, active_experts],
            kernel_bundle=_kernel_bundle,
            attrs={"num_experts": int(num_experts)},
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_sort_expertidx_and_token_count(
        expert_idx, int(num_experts))
