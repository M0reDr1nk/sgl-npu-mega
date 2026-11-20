"""Compact a dense per-expert count vector into active expert ids."""

from torch import Tensor
import torch

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Real kernel: reuse matmulA5_w4a8 (A8W4 MX batched matmul) ──────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("compact_active_experts")
_KERNEL_NAME = "compact_active_experts"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_compact_active_experts(expert_counts: Tensor) -> Tensor:
    """Return ``[active_count, active_expert_id...]`` in a fixed E+1 tensor."""
    ctx = _get_capture_context()
    if ctx is not None:
        active_experts = torch.empty(
            expert_counts.shape[0] + 1,
            dtype=torch.int32,
            device=expert_counts.device,)
        opnode = OpNode.from_capture(
            op_name="compact_active_experts",
            inputs=[expert_counts],
            outputs=[active_experts],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.compact_active_experts(expert_counts)