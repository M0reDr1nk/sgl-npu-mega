"""``moe_compute_expert_tokens`` — AscendC MoE expert token counting.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List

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
_KERNEL_O = kernel_object_path("moe_compute_expert_tokens")
_KERNEL_NAME = "mega_moe_compute_expert_tokens"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_compute_expert_tokens(
    sorted_experts: Tensor, num_experts: int,
) -> Tensor:
    """Capture-aware AscendC moe_compute_expert_tokens.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_moe_compute_expert_tokens`` and returns a placeholder.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(num_experts, dtype=torch.int32, device=sorted_experts.device)
        opnode = OpNode.from_capture(
            op_name="moe_compute_expert_tokens",
            inputs=[sorted_experts],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_compute_expert_tokens(sorted_experts, num_experts)
