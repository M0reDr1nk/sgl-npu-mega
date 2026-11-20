"""``matmul_transpose`` — AscendC matmul with batch.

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
_KERNEL_O = kernel_object_path("matmul_transpose")
_KERNEL_NAME = "mega_matmul_transpose"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULTRANSPOSE,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_matmul_transpose(
        A: Tensor, B: Tensor
) -> Tensor:
    """Capture-aware AscendC matmul with batch.

    Args:
        A:       BFP16 activation ``[M, B, K]``.
        B:       BFP16 weight ``[B, K, N]``.

    Returns:
        Output ``[M, B, N]`` (bfloat16).

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        if A.ndim != 3 or B.ndim != 3:
            raise ValueError(f"AscendC matmul_transpose expects two 3D input, got {A.ndim}D and {B.ndim}D")
        if A.shape[1:] != B.shape[:2]:
            raise ValueError(f"AscendC matmul_transpose expects A.shape[1:] == B.shape[:2], got {A.shape[1:]} and {B.shape[:2]}")
        Y = torch.empty(*A.shape[:2], B.shape[-1], dtype=A.dtype, device=A.device)
        opnode = OpNode.from_capture(
            op_name="matmul_transpose",
            inputs=[A, B],
            outputs=[Y],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.matmul_transpose(A, B)
