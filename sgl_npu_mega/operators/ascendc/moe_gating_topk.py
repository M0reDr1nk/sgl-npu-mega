"""``moe_gating_topk`` — AscendC MoE gating with top-k selection (A5 variant).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

This is the A5 platform variant — different from ``moe_gating_topk_softmax``
(non-A5).  It produces top-k expert indices and softmax weights.
"""

from typing import Tuple

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from sgl_npu_mega.operators.ascendc import blockrt_ops

from blockrt.constants import kernel_object_path

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
_KERNEL_O = kernel_object_path("moe_gating_topk", "moe_gating_topk")
_KERNEL_NAME = "moe_gating_topk"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MOE_GATING_TOPK,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_gating_topk(
    x: Tensor, bias: Tensor, workspace: Tensor, k: int = 8,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Capture-aware AscendC moe_gating_topk.

    Args:
        x: Input gating tensor, shape ``(row, col)``, dtype float32.
        bias: Bias tensor, shape ``(col,)``, dtype float32.
        workspace: Workspace tensor, shape ``(row, col)``, dtype float32.

    Returns:
        ``(y, expertIdx, out)``:
        - y: Top-k softmax weights, shape ``(row, k)``, dtype float32.
        - expertIdx: Top-k expert indices, shape ``(row, k)``, dtype int32.
        - out: Input-preserved tensor, shape ``(row, col)``, dtype float32.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        row, col = x.shape
        y = torch.empty(row, k, dtype=torch.float32, device=x.device)
        expert_idx = torch.empty(row, k, dtype=torch.int32, device=x.device)
        out = torch.empty(row, col, dtype=torch.float32, device=x.device)
        opnode = OpNode.from_capture(
            op_name="moe_gating_topk",
            inputs=[x, bias, workspace],
            outputs=[y, expert_idx, out],
            kernel_bundle=_kernel_bundle,
            attrs={"k": int(k)},
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_gating_topk(x, bias, workspace, int(k))
