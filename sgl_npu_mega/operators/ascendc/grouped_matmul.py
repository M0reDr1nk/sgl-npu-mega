"""``grouped_matmul`` — AscendC grouped matrix multiply (MoE experts).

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
_KERNEL_O = kernel_object_path("grouped_matmul")
_KERNEL_NAME = "mega_grouped_matmul"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.GROUPEDMATMUL,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_grouped_matmul(
    x: Tensor, weights: Tensor, group_list: Tensor,
) -> Tensor:
    """Capture-aware AscendC grouped_matmul.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_grouped_matmul`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(
            *x.shape[:-1], weights.shape[1],
            dtype=x.dtype, device=x.device,
        )
        opnode = OpNode.from_capture(
            op_name="grouped_matmul",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.grouped_matmul(x, weights, group_list)
