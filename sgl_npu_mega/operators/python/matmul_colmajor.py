"""``allreduce`` — AscendC shared-memory ring allreduce.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List
import math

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

_KERNEL_O = kernel_object_path("matmulA5")
_KERNEL_NAME = "tiled_matmul_columnmajorA5"


_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMUL,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_matmul_colmajor(A: torch.Tensor, B: torch.Tensor, rankSize: int, total_tiles: int = -1) -> torch.Tensor:
    """Capture-aware AscendC allreduce.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_allreduce`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.

    Args:
        total_tiles: Total tile count hint forwarded to the C++ TilingFunc via
            ``attrs["tile_count"]``.  When ``>= 1`` the C++ side uses this value
            instead of computing the tile count internally; ``-1`` (default)
            means "let C++ decide" (backward compatible).
    """
    ctx = _get_capture_context()
    
    #todo: 这里A, B的layout要跟C++对齐
    if ctx is not None:
        if A.ndim == 1:
            M = A.shape[0]
            K = 1
        else:
            M, K = math.prod(A.shape[:-1]), A.shape[-1]
        N = B.shape[0]
        out = torch.empty((M, B.shape[0]), dtype=A.dtype, device=A.device)
        if K!=  B.shape:
            # print(f"{A.shape=} {B.shape=}", flush=True)
            assert(K == B.shape[1])
        if not A.is_contiguous():
            raise RuntimeError(
                "matmul capture requires a contiguous A: the kernel reads it as "
                f"[{M}, {K}], got shape={tuple(A.shape)} strides={tuple(A.stride())}"
            )
        shape_overrides = (
            {0: [int(M), int(K)]} if tuple(A.shape) != (int(M), int(K)) else None
        )
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        opnode = OpNode.from_capture(
            #! note: 这个opName与MK DEFINE OP 对齐, _KERNEL_NAME与实现对齐.
            op_name="matmul_lmheadA5",
            inputs=[A, B],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs=attrs,
            input_shape_overrides=shape_overrides,
        )
        ctx.record(opnode)

        return out

    return blockrt_ops.matmul(A, B)
