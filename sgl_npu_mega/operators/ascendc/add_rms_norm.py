"""``add_rms_norm`` — AscendC fused add + RMSNorm.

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
_KERNEL_O = kernel_object_path("add_rms_norm")
_KERNEL_NAME = "add_rms_norm"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.ADDRMSNORM,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_add_rms_norm(
    x1: Tensor, x2: Tensor, gamma: Tensor, epsilon: float = 1e-5,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Capture-aware AscendC add_rms_norm (fused residual add + RMSNorm).

    Returns ``(output, residual, rstd)``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(x1)
        # The AscendC kernel writes one FP32 reciprocal standard deviation
        # per input row.  Keep this allocation consistent with both the op
        # schema and the eager launcher; allocating it as BF16 would provide
        # only half of the required storage and let the kernel write past the
        # output buffer.
        rstd = torch.empty(
            (x1.shape[0], 1), dtype=torch.float32, device=x1.device
        )
        assert(x1.dtype == x2.dtype)
        residual = torch.empty_like(x1, dtype=x1.dtype)
        opnode = OpNode.from_capture(
            op_name="add_rms_norm",
            inputs=[x1, x2, gamma],
            outputs=[out, residual, rstd],
            kernel_bundle=_kernel_bundle,
            attrs={"epsilon": float(epsilon)},
        )
        return ctx.record(opnode)

    return blockrt_ops.add_rms_norm(x1, x2, gamma, epsilon)
