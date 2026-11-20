"""``add`` — AscendC ewise add.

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
_KERNEL_O = kernel_object_path("add")
_KERNEL_NAME = "add"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_add(x1: Tensor,x2: Tensor) -> Tensor:
    """Capture-aware AscendC add.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_add`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    assert(x1.shape == x2.shape)
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(x1, dtype=x1.dtype, device=x1.device)
        opnode = OpNode.from_capture(
            op_name="add",
            inputs=[x1, x2],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.add(x1, x2)
