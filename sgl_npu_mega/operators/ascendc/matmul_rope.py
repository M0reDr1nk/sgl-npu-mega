"""``matmul_rope`` — AscendC combine matmul and rope with different parts of input.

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
_KERNEL_O = kernel_object_path("matmul_rope")
_KERNEL_NAME = "mega_matmul_rope"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MATMULROPE,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_matmul_rope(
        X: Tensor, W: Tensor, Sin: Tensor, Cos: Tensor
) -> Tensor:
    """Capture-aware AscendC combine matmul and rope with different parts of input.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty((X.shape[0], W.shape[0], W.shape[-1] + Sin.shape[1]), dtype=W.dtype, device=X.device)
        opnode = OpNode.from_capture(
            op_name="matmul_rope",
            inputs=[X, W, Sin, Cos],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.matmul_rope(X, W, Sin, Cos)
