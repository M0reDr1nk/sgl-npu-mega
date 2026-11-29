"""``matmul_rope`` — AscendC combine matmul and rope with different parts of input.

Two implementations, selected by ``MK_MATMUL_ROPE_CAST_IN_PREV`` and X's dtype:

* ``MK_MATMUL_ROPE_CAST_IN_PREV=1`` and X is **BF16** — fine-grained single-op
  path. ``q_b_proj`` already published BF16 (V4 ``out_dtype=1`` fixpipe cast),
  so records one ``matmul_rope_fine`` OpNode. No cast op, no workSpace.
* default / ``MK_MATMUL_ROPE_CAST_IN_PREV=0`` (or X is FP32) — dual-op form.
  Under DAG capture records two ``OpNode``s (``matmul_rope_cast`` then
  ``matmul_rope``). ``matmul_rope_cast`` FP32→BF16-casts X's matmul columns
  into a real workSpace graph tensor; ``matmul_rope`` reads it with
  fine-grained (b, n) tile-graph dependencies. In eager mode calls the C++
  host wrapper directly via pybind11.
"""

import os

import torch
from torch import Tensor

from blade.graph.ops import (
    AscendCOp,
    CaptureResult,
    KernelBundle,
    KernelType,
    OpNode,
    OpType,
    register,
)
from blade.graph.constants import kernel_object_path
from blade.graph.capture.registry import _get_capture_context

from sgl_npu_mega.operators.python import blockrt_ops

MATMULROPE = OpType.register("MATMULROPE")


def _cast_in_prev() -> bool:
    return os.getenv("MK_MATMUL_ROPE_CAST_IN_PREV", "0") != "0"


@register("mk_ascendc", op_type=MATMULROPE, kernel_type=KernelType.AscendC_MIX)
class MatmulRopeOp(AscendCOp):
    schema = "matmul_rope(Tensor x, Tensor w, Tensor sin, Tensor cos) -> Tensor"
    kernel = "mega_matmul_rope"
    kernel_object = "matmul_rope"

    def _preflight(self, X: Tensor) -> None:
        use_fine = _cast_in_prev() and X.dtype == torch.bfloat16
        if not use_fine and X.dtype != torch.float32:
            shape = tuple(X.shape)
            raise TypeError(
                f"matmul_rope dual path expects fp32 X, got {X.dtype} "
                f"(shape {shape}); set MK_MATMUL_ROPE_CAST_IN_PREV=1 and "
                f"publish BF16 X from q_b_proj, or keep fp32 X"
            )

    @property
    def _cast_bundle(self) -> KernelBundle:
        return KernelBundle(
            kernel_fn=kernel_object_path("matmul_rope_cast"),
            kernel_name="matmul_rope_cast",
            op_type=MATMULROPE,
            kernel_type=KernelType.AscendC_VEC,
        )

    @property
    def _fine_bundle(self) -> KernelBundle:
        return KernelBundle(
            kernel_fn=kernel_object_path("matmul_rope_fine"),
            kernel_name="matmul_rope_fine",
            op_type=MATMULROPE,
            kernel_type=KernelType.AscendC_MIX,
        )

    def capture(self, X: Tensor, W: Tensor, Sin: Tensor, Cos: Tensor):
        self._preflight(X)
        use_fine = _cast_in_prev() and X.dtype == torch.bfloat16
        out = torch.empty(
            (X.shape[0], W.shape[0], W.shape[-1] + Sin.shape[1]),
            dtype=W.dtype, device=X.device,
        )
        if use_fine:
            return CaptureResult(
                inputs=[X, W, Sin, Cos],
                outputs=[out],
                options={
                    "op_name": "matmul_rope_fine",
                    "kernel_bundle": self._fine_bundle,
                },
            )
        # Rank-3 [B*S, numHead, matmulK] — same contiguous bytes as the old
        # flat [B*S, numHead*matmulK], but tileDim "n" stays in head units so
        # cast and matmul share one (b, n) dependency grid.
        workspace = torch.empty(
            (X.shape[0], W.shape[0], W.shape[1]),
            dtype=W.dtype, device=X.device,
        )
        _get_capture_context().record(OpNode.from_capture(
            op_name="matmul_rope_cast",
            inputs=[X, W],
            outputs=[workspace],
            kernel_bundle=self._cast_bundle,
        ))
        return CaptureResult(
            inputs=[X, W, Sin, Cos, workspace],
            outputs=[out],
            options={
                "op_name": "matmul_rope",
                "kernel_bundle": self._bundle,
            },
        )

    def eager(self, X: Tensor, W: Tensor, Sin: Tensor, Cos: Tensor):
        self._preflight(X)
        return blockrt_ops.matmul_rope(X, W, Sin, Cos)
