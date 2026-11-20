"""``zeros_like`` — AscendC out-of-place zeros_like.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Maps to ``aclnnInplaceZero_ZerosLikeAiCore_ZerosLike``: the kernel writes a
zero-filled tensor with the same shape/dtype as the input (the input value is
unused by the kernel).  Input/output are 2-D ``(M, N)`` INT32.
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
_KERNEL_O = kernel_object_path("zeros_like")
_KERNEL_NAME = "zeros_like"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_zeros_like(x: Tensor) -> Tensor:
    """Capture-aware AscendC zeros_like.

    Args:
        x: Input tensor, shape ``(M, N)``, dtype int32.

    Returns:
        ``y``: Zero-filled tensor, shape ``(M, N)``, same dtype as ``x``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.zeros_like(x, dtype=x.dtype, device=x.device)
        opnode = OpNode.from_capture(
            op_name="zeros_like",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.zeros_like(x)
