"""``matmul`` — A5 AscendC matmul with dtype-based kernel dispatch.

Under capture it records an ``OpNode`` carrying the selected A5 kernel and
returns a placeholder output; in eager mode it calls the C++ host wrapper.
"""

import math

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelBundle, KernelType, OpType, register
from blade.graph.constants import kernel_object_path

from sgl_npu_mega.operators.python import blockrt_ops

MATMUL = OpType.register("MATMUL")

_KERNEL_O = kernel_object_path("matmulA5")
_BF16_KERNEL_BUNDLE = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="tiled_matmulA5",
    op_type=MATMUL,
    kernel_type=KernelType.AscendC_CUBE,
)


@register("mk_ascendc", op_type=MATMUL, kernel_type=KernelType.AscendC_CUBE)
class MatmulOp(AscendCOp):
    schema = "matmul(Tensor x, Tensor y, int total_tiles=-1) -> Tensor"
    # ``kernel`` is the name that crosses to C++; the .o basename is separate.
    kernel = "tiled_matmulA5"
    kernel_object = "matmulA5"

    # ── helpers ────────────────────────────────────────────────────────────
    def _select_matmul_variant(self, A: Tensor, B: Tensor):
        signature = (A.dtype, B.dtype)
        if signature == (torch.bfloat16, torch.bfloat16):
            return "matmulA5", _BF16_KERNEL_BUNDLE, torch.bfloat16
        raise RuntimeError(
            "matmul supports only BF16 x BF16 -> BF16, "
            f"got {A.dtype} x {B.dtype}"
        )

    def _preflight(self, A: Tensor, B: Tensor) -> None:
        """Validation that must also run in eager mode (it used to)."""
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

    # ── entry points ───────────────────────────────────────────────────────
    def capture(self, A: Tensor, B: Tensor, total_tiles: int = -1):
        self._preflight(A, B)
        op_name, kernel_bundle, _out_dtype = self._select_matmul_variant(A, B)
        if A.ndim == 1:
            M = 1
            K = A.shape[0]
        else:
            M, K = math.prod(A.shape[:-1]), A.shape[-1]
        N = B.shape[1]
        if K != B.shape[0]:
            raise RuntimeError(f"matmul inner dim mismatch: {K} vs {B.shape[0]}")
        out = torch.empty((M, B.shape[1]), dtype=A.dtype, device=A.device)
        A_2d = A.view(M, K)
        attrs = {"tile_count": total_tiles} if total_tiles >= 0 else {}
        return CaptureResult(
            inputs=[A_2d, B],
            outputs=[out],
            options={"op_name": op_name, "kernel_bundle": kernel_bundle, "attrs": attrs},
            meta=(M, N),
        )

    def reshape(self, recorded, meta):
        """The graph sees a 2-D input; callers expect the original rank."""
        if meta is None:
            return recorded
        M, N = meta
        return recorded.view(M, N)

    def eager(self, A: Tensor, B: Tensor, total_tiles: int = -1):
        # ``total_tiles`` is a capture-time hint; eager keeps the old call shape.
        self._preflight(A, B)
        # Variant selection used to run before the capture-context check, so
        # eager mode must retain its BF16×BF16 dtype guard as well.
        self._select_matmul_variant(A, B)
        return blockrt_ops.matmul(A, B)
