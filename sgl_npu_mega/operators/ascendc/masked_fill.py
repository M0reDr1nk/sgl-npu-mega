"""``masked_fill`` — AscendC where-ELSE scalar fill (mask ? value : x).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Maps to ``aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill``:
``y[i][j] = mask[i] ? value : x[i][j]``.  Inputs are ``x`` (BF16, ``[M, inner]``),
``mask`` (BOOL/uint8, ``[M, 1]`` broadcast along the last dim) and ``value``
(1-element BF16 tensor acting as a scalar); output ``y`` (BF16, ``[M, inner]``).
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
_KERNEL_O = kernel_object_path("masked_fill")
_KERNEL_NAME = "masked_fill"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_masked_fill(x: Tensor, mask: Tensor, value: Tensor) -> Tensor:
    """Capture-aware AscendC masked_fill.

    Args:
        x: Input tensor, shape ``(M, inner)``, dtype bfloat16.
        mask: Condition mask, shape ``(M, 1)``, dtype bool/uint8 (broadcast
            along the last dim); truthy rows select ``value``.
        value: 1-element tensor ``(1,)``, dtype bfloat16 — the fill scalar.

    Returns:
        ``y``: Result, shape ``(M, inner)``, dtype bfloat16, where
        ``y[i][j] = mask[i] ? value : x[i][j]``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(x)
        opnode = OpNode.from_capture(
            op_name="masked_fill",
            inputs=[x, mask, value],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.masked_fill(x, mask, value)
