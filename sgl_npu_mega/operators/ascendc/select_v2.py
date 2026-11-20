"""``select_v2`` — AscendC where (cond ? true_val : false_val), row-broadcast.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Maps to ``aclnnSWhere_SelectV2``: ``y[i][j] = cond[i] ? true_val[i][j] :
false_val[i][j]``.  ``cond`` is 1-D BOOL (uint8) ``[M]``; ``true_val`` and
``false_val`` are 2-D ``[M, inner]`` whose dtype (INT32 or BF16) determines the
output dtype; ``y`` is ``[M, inner]``.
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
_KERNEL_O = kernel_object_path("select_v2")
_KERNEL_NAME = "select_v2"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_select_v2(cond: Tensor, true_val: Tensor, false_val: Tensor) -> Tensor:
    """Capture-aware AscendC select_v2.

    Args:
        cond: 1-D condition mask, shape ``(M,)``, dtype bool (uint8).
        true_val: 2-D ``(M, inner)`` value used where ``cond`` is truthy.
        false_val: 2-D ``(M, inner)`` value used where ``cond`` is falsy.

    Returns:
        ``y``: Select result, shape ``(M, inner)``, dtype matching ``true_val``,
        where ``y[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        inner = true_val.shape[-1]
        out = torch.empty(
            (cond.shape[0], inner), dtype=true_val.dtype, device=cond.device,
        )
        opnode = OpNode.from_capture(
            op_name="select_v2",
            inputs=[cond, true_val, false_val],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.select_v2(cond, true_val, false_val)
