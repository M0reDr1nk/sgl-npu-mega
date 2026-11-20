"""``concat_D`` — AscendC concat along the last dimension.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.

The underlying C++ op lives in ``sgl_npu_mega/operators/ascendc/concat_D`` and is
registered as two schemas (``concat_D_2d`` / ``concat_D_3d``) that share one
``__global__`` kernel entry ``concat_D``.  Both concatenate two equal-leading-
dim tensors along their **last** dimension:

    2D:  y[b, n1+n2]      = cat(x1[b, n1], x2[b, n2])
    3D:  y[b, m, n1+n2]   = cat(x1[b, m, n1], x2[b, m, n2])

This wrapper dispatches the right schema implicitly via the input rank, using
the same kernel bundle (the kernel symbol is identical for both ranks).
"""

from typing import List

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("concat_D")
_KERNEL_NAME = "concat_D"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_concat_D(x1: Tensor, x2: Tensor) -> Tensor:
    """Capture-aware AscendC concat_D.

    Args:
        x1: First input, shape ``(..., n1)``, dtype bf16.
        x2: Second input, shape ``(..., n2)``, dtype bf16.  Its leading dims
            must match ``x1``'s.

    Returns:
        ``y``: Concatenation along the last dim, shape ``(..., n1 + n2)``,
        same leading dims as ``x1``.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(
            *x1.shape[:-1], x1.shape[-1] + x2.shape[-1],
            dtype=x1.dtype, device=x1.device,
        )
        opnode = OpNode.from_capture(
            op_name="concat_D_2d",
            inputs=[x1, x2],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.concat_D(x1, x2)
