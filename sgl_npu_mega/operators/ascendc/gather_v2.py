"""``gather_v2`` — AscendC gather_v2 look-up.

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
_KERNEL_O = kernel_object_path("gather_v2")
_KERNEL_NAME = "gather_v2"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ELEMENTWISE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_gather_v2(weight: Tensor, indices: Tensor) -> Tensor:
    """Capture-aware AscendC gather_v2.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``gather_v2`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(
            *indices.shape, weight.shape[-1],
            dtype=weight.dtype, device=weight.device,
        )
        # print(f"[_impl_gather_v2]{out.shape=}")
        opnode = OpNode.from_capture(
            op_name="gather_v2",
            inputs=[weight, indices],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        # print(opnode)
        ctx.record(opnode)
        return out

    return blockrt_ops.gather_v2(weight, indices)
