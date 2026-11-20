"""``scatter_update_scalar`` — AscendC functional single-row update.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

This is the scalar-index variant of ``scatter_update``: ``indices`` is a single
number (not a tensor) selecting one row of ``data``'s first dimension; a single-row
``updates (1, N)`` wholly replaces ``data[indices, :]``.  The number is forwarded
as the ``index`` op attribute (see ``register_scatter_update_scalar.cpp``
``ScatterUpdateScalarTilingFunc`` / the ``index`` tiling field).
"""

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("scatter_update_scalar")
_KERNEL_NAME = "scatter_update_scalar"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.SCATTERUPDATE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_scatter_update_scalar(Data: Tensor, index: int, Updates: Tensor) -> Tensor:
    """Capture-aware AscendC scatter_update_scalar.

    Args:
        Data: Base tensor, shape ``(M, N)``.
        index: Single ``int`` selecting one row of ``Data``'s first dimension.
        Updates: Single row ``(1, N)`` used to replace ``Data[index, :]``.

    Returns:
        ``y``: Updated copy of ``Data``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty_like(Data).set_(Data.untyped_storage()).reshape(Data.shape)
        opnode = OpNode.from_capture(
            op_name="scatter_update_scalar",
            inputs=[Data, Updates],
            outputs=[y],
            kernel_bundle=_kernel_bundle,
            attrs={"index": int(index)},
        )
        return ctx.record(opnode)

    return blockrt_ops.scatter_update_scalar(Data, int(index), Updates)
