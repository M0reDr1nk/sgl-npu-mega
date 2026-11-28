"""``matmul_f32_bf16`` — A5 AscendC MoE-router matmul.

Gate / router contract: BF16 A x BF16 B (column-major, B = [N, K]) -> FP32 C.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode the kernel has no C++ host launcher, so we fail loudly rather
than dispatch to the wrong kernel.
"""

import torch
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context
from blade.graph.constants import kernel_object_path

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
_KERNEL_O = kernel_object_path("matmulA5")
_KERNEL_NAME = "tiled_matmulA5_f32_bf16"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULF32BF16,
    kernel_type=KernelType.AscendC_CUBE,
)


def _impl_matmul_f32_bf16(A: Tensor, B: Tensor, total_tiles: int = -1) -> Tensor:
    """Capture-aware A5 MoE-router matmul: BF16 A x BF16 B -> FP32.

    Layout follows ``matmul_colmajor`` / ``tiled_matmul_columnmajorA5``:
    ``A`` is ``[M, K]`` and ``B`` (the router weight) is ``[N, K]``, so the
    kernel computes ``A @ B^T`` -> ``[M, N]`` in FP32.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: raises (no C++ host launcher for this kernel ABI).

    Args:
        total_tiles: Total tile count hint forwarded to the C++ TilingFunc via
            ``attrs["tile_count"]``.  When ``>= 1`` the C++ side uses this value
            instead of computing the tile count internally; ``-1`` (default)
            means "let C++ decide" (backward compatible).
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            "matmul_f32_bf16 requires A and B to be 2D, "
            f"got {A.shape=} {B.shape=}"
        )
    if A.device != B.device:
        raise RuntimeError(
            f"matmul_f32_bf16 requires A and B on the same device, "
            f"got {A.device} and {B.device}"
        )

    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty((A.shape[0], B.shape[0]), dtype=torch.float32, device=A.device)

        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        opnode = OpNode.from_capture(
            op_name="matmulA5_f32_bf16",
            inputs=[A, B],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs=attrs,
        )
        return ctx.record(opnode)

    raise RuntimeError(
        "matmul_f32_bf16 is only supported under DAGCapture; "
        "the legacy AscendC eager launcher does not expose the A5 router kernel ABI"
    )
