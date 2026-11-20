"""``equal`` — AscendC scalar elementwise equality (out[i] = x[i] == scalar).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

Maps to ``aclnnGeScalar`` (``==`` branch): input ``x`` (INT32, ``[N]``) plus a
scalar **number** (an attribute, ``scalar_value``) produce a BOOL (uint8)
output ``[N]``.  The scalar is no longer a ``[1]`` tensor input; it is passed
as the op attribute ``scalar_value``.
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
_KERNEL_O = kernel_object_path("equal")
_KERNEL_NAME = "equal"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_equal(x: Tensor, scalar: int) -> Tensor:
    """Capture-aware AscendC equal.

    Args:
        x: Input tensor, shape ``(N,)``, dtype int32.
        scalar: Scalar **number** compared against each element (an op
            attribute, ``scalar_value``).

    Returns:
        ``y``: BOOL elementwise ``x[i] == scalar``, shape ``(N,)``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        # torch.zeros (not torch.empty): a skipped/never-executed equal kernel
        # leaves the placeholder buffer untouched, and an all-False mask is
        # exactly its correct semantics.  torch.empty would dump whatever old
        # bytes the reused device buffer happened to hold (e.g. 0,1,0,1).
        out = torch.zeros(x.shape[0], dtype=torch.uint8, device=x.device)
        opnode = OpNode.from_capture(
            op_name="equal",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={"scalar_value": int(scalar)},
        )
        return ctx.record(opnode)

    return blockrt_ops.equal(x, scalar)
