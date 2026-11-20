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

_KERNEL_O = kernel_object_path("matmul_mxfp8")
_KERNEL_NAME = "mega_matmul_mxfp8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULMXFP8,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_matmul_mxfp8(
        A: Tensor, B: Tensor, dequantScaleA: Tensor, dequantScaleB: Tensor,
        total_tiles: int = -1,
) -> Tensor:
    """Capture-aware AscendC matmul (mxfp8 inputs).

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.

    Args:
        total_tiles: Total tile count hint forwarded to the C++ TilingFunc via
            ``attrs["tile_count"]``.  When ``>= 1`` the C++ side uses this value
            instead of computing the tile count internally; ``-1`` (default)
            means "let C++ decide" (backward compatible).
    """
    ctx = _get_capture_context()
    if ctx is not None:
        if A.ndim != 2 or B.ndim != 4:
            raise ValueError(f"A must be 2D and B must be 4D(nz). A.dim is ${A.ndim}, shape is ${A.shape}, B.dim is ${B.ndim}, shape is ${B.shape}")
        out = torch.empty((A.shape[0], B.shape[0] * B.shape[-1]), dtype=torch.float32, device=A.device)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        opnode = OpNode.from_capture(
            op_name="matmul_mxfp8",
            inputs=[A, B, dequantScaleA, dequantScaleB],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs=attrs,
        )
        return ctx.record(opnode)

    return blockrt_ops.matmul_mxfp8(A, B, dequantScaleA, dequantScaleB)

