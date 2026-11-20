"""``matmul_mxfp8`` — AscendC matmul with mxfp8 inputs.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List, Tuple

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
_KERNEL_O = kernel_object_path("matmulA5_w4a8")
_KERNEL_NAME = "matmul_w4a8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULW4A8,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_matmul_w4a8(
        A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor, upGate:bool = False
) -> Tensor:
    """Capture-aware AscendC matmul (mxfp8 inputs).

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        if A.ndim != 2 or B.ndim != 4:
            raise ValueError("A must be 2D and B must be 4D(nz).")
        print(f"_impl_matmul_w4a8 {A.shape}", flush=True)
        print(f"_impl_matmul_w4a8 {B.shape}", flush=True)
        if upGate:
            out = torch.empty((A.shape[0], B.shape[1] * B.shape[2] * 2), dtype=torch.bfloat16, device=A.device)
        else:
            out = torch.empty((A.shape[0], B.shape[1] * B.shape[2]), dtype=torch.bfloat16, device=A.device)
        opnode = OpNode.from_capture(
            op_name="matmulA5_w4a8",
            inputs=[A, B, dequantScaleA, dequantScaleB],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.matmul_w4a8(A, B, dequantScaleA, dequantScaleB)
