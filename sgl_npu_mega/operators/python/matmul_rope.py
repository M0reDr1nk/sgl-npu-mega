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

from typing import List, Tuple

import os

import torch
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context
from pathlib import Path

from sgl_npu_mega.operators.python import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blade.graph.constants import kernel_object_path


def _cast_in_prev() -> bool:
    return os.getenv("MK_MATMUL_ROPE_CAST_IN_PREV", "0") != "0"


_KERNEL_O = kernel_object_path("matmul_rope")
_KERNEL_NAME = "mega_matmul_rope"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULROPE,
    kernel_type=KernelType.AscendC_MIX,
)

# Cast half: X (FP32) -> workSpace (BF16).
_CAST_KERNEL_O = kernel_object_path("matmul_rope_cast")
_cast_kernel_bundle = KernelBundle(
    kernel_fn=_CAST_KERNEL_O,
    kernel_name="matmul_rope_cast",
    op_type=OpType.MATMULROPE,
    kernel_type=KernelType.AscendC_VEC,
)

# Fine path: single MIX, X already BF16 (MK_MATMUL_ROPE_CAST_IN_PREV=1).
_FINE_KERNEL_O = kernel_object_path("matmul_rope_fine")
_fine_kernel_bundle = KernelBundle(
    kernel_fn=_FINE_KERNEL_O,
    kernel_name="matmul_rope_fine",
    op_type=OpType.MATMULROPE,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_matmul_rope(
        X: Tensor, W: Tensor, Sin: Tensor, Cos: Tensor
) -> Tensor:
    """Capture-aware AscendC combine matmul and rope with different parts of input.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records OpNode(s) and
      returns the placeholder output. Fine path (``MK_MATMUL_ROPE_CAST_IN_PREV=1``
      + BF16 X) records a single ``matmul_rope_fine``; dual path records
      ``matmul_rope_cast`` then ``matmul_rope``.
    - In eager mode: calls the C++ host wrapper directly via pybind11.
    """
    use_fine = _cast_in_prev() and X.dtype == torch.bfloat16
    if not use_fine and X.dtype != torch.float32:
        shape = tuple(X.shape)
        raise TypeError(
            f"matmul_rope dual path expects fp32 X, got {X.dtype} "
            f"(shape {shape}); set MK_MATMUL_ROPE_CAST_IN_PREV=1 and "
            f"publish BF16 X from q_b_proj, or keep fp32 X"
        )
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty(
            (X.shape[0], W.shape[0], W.shape[-1] + Sin.shape[1]),
            dtype=W.dtype, device=X.device,
        )
        if use_fine:
            ctx.record(OpNode.from_capture(
                op_name="matmul_rope_fine",
                inputs=[X, W, Sin, Cos],
                outputs=[out],
                kernel_bundle=_fine_kernel_bundle,
            ))
            return out
        # Rank-3 [B*S, numHead, matmulK] — same contiguous bytes as the old
        # flat [B*S, numHead*matmulK], but tileDim "n" stays in head units so
        # cast and matmul share one (b, n) dependency grid.
        workspace = torch.empty(
            (X.shape[0], W.shape[0], W.shape[1]),
            dtype=W.dtype, device=X.device,
        )
        ctx.record(OpNode.from_capture(
            op_name="matmul_rope_cast",
            inputs=[X, W],
            outputs=[workspace],
            kernel_bundle=_cast_kernel_bundle,
        ))
        ctx.record(OpNode.from_capture(
            op_name="matmul_rope",
            inputs=[X, W, Sin, Cos, workspace],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        ))
        return out

    return blockrt_ops.matmul_rope(X, W, Sin, Cos)
