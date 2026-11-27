"""A5 AscendC matmul with dtype-based kernel dispatch.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

import math

import torch

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context
from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("matmulA5")


_BF16_KERNEL_BUNDLE = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="tiled_matmulA5",
    op_type=OpType.MATMUL,
    kernel_type=KernelType.AscendC_CUBE,
)


def _select_matmul_variant(A: torch.Tensor, B: torch.Tensor):
    signature = (A.dtype, B.dtype)
    if signature == (torch.bfloat16, torch.bfloat16):
        return "matmulA5", _BF16_KERNEL_BUNDLE, torch.bfloat16
    raise RuntimeError(
        "matmul supports only BF16 x BF16 -> BF16, "
        f"got {A.dtype} x {B.dtype}"
    )


def _impl_matmul(A: torch.Tensor, B: torch.Tensor, total_tiles: int = -1) -> torch.Tensor:
    """Capture-aware A5 matmul.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying the selected A5 kernel and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.

    Args:
        total_tiles: Total tile count hint forwarded to the C++ TilingFunc via
            ``attrs["tile_count"]``.  When ``>= 1`` the C++ side uses this value
            instead of computing the tile count internally; ``-1`` (default)
            means "let C++ decide" (backward compatible).
    """
    if A.ndim < 1 or B.ndim != 2:
        raise RuntimeError(
            "matmul requires A: n-D (..., K), B: 2-D (K, N), "
            f"got {A.shape}, {B.shape}"
        )
    if A.device != B.device:
        raise RuntimeError(
            f"matmul requires A and B on the same device, got {A.device} and {B.device}"
        )
    if not A.is_contiguous() or not B.is_contiguous():
        raise RuntimeError("matmul requires contiguous A and B")

    op_name, kernel_bundle, out_dtype = _select_matmul_variant(A, B)
    ctx = _get_capture_context()

    if ctx is not None:
        if A.ndim == 1:
            M = 1
            K = A.shape[0]
        else:
            M, K = math.prod(A.shape[:-1]), A.shape[-1]
        N = B.shape[1]
        if K != B.shape[0]:
            raise RuntimeError(f"matmul inner dim mismatch: {K} vs {B.shape[0]}")
        # out = torch.empty((M, N), dtype=out_dtype, device=A.device)
        # out = torch.empty((M, B.shape[0]), dtype=A.dtype, device=A.device)
        out = torch.empty((M, B.shape[1]), dtype=A.dtype, device=A.device)
        shape_overrides = (
            {0: [int(M), int(K)]} if tuple(A.shape) != (int(M), int(K)) else None
        )
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        opnode = OpNode.from_capture(
            op_name=op_name,
            inputs=[A, B],
            outputs=[out],
            kernel_bundle=kernel_bundle,
            attrs=attrs,
            input_shape_overrides=shape_overrides,
        )
        ctx.record(opnode)

        return out

    return blockrt_ops.matmul(A, B)

