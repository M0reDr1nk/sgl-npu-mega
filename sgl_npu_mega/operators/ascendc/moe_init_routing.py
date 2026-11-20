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
_KERNEL_O = kernel_object_path("moe_init_routing_v3")
_KERNEL_NAME = "moe_init_routing_v3"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MoeInitRouting,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_init_routing(
    x: Tensor, expert_idx: Tensor, expanded_row_idx: Tensor, sort_expert_and_token_count: Tensor, num_experts: int
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC moe_init_routing.

    Returns ``(expanded_x, expanded_row_idx, expanded_expert_idx)``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        num_tokens, hidden_size = x.shape
        top_k = expert_idx.shape[-1]
        total = num_tokens * top_k
        expanded_x = torch.empty(
            total, hidden_size, dtype=torch.float8_e4m3fn, device=x.device)
        # The v3 kernel emits one E8M0 scale per 32 activation values and
        # stores scales as adjacent pairs.  Keep the captured placeholder
        # identical to the registered schema [M, ceil(K/32)/2, 2].  The old
        # [M, K/32, 2] declaration doubled each row's logical stride, while
        # grouped_matmul_w4a8 advances by ceil(K/64)*2 bytes; rows after the
        # first consequently consumed the wrong activation scales.
        scale_blocks = (hidden_size + 31) // 32
        scale_pairs = (scale_blocks + 1) // 2
        expanded_scale = torch.empty(
            total, scale_pairs, 2, dtype=torch.float8_e8m0fnu, device=x.device)
        opnode = OpNode.from_capture(
            op_name="moe_init_routing_v3",
            inputs=[x, expert_idx, expanded_row_idx, sort_expert_and_token_count],
            outputs=[expanded_x, expanded_scale],
            kernel_bundle=_kernel_bundle,
            attrs={"num_experts": int(num_experts)},
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_init_routing(
        x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
        int(num_experts))
