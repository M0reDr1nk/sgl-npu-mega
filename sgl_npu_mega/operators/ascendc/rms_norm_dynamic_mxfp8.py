"""``rms_norm_dynamic_mxfp8`` — AscendC fused rms_norm and dynamic_quant(mxfp8).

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
_KERNEL_O = kernel_object_path("rms_norm_dynamic_mxfp8")
_KERNEL_NAME = "mega_rms_norm_dynamic_mxfp8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.RMSNORMDYNAMICMXFP8,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_rms_norm_dynamic_mxfp8(
        X: Tensor, Gamma: Tensor, epsilon: float = 1e-5
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC fused rms_norm and dynamic_quant(mxfp8).

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    MXFP8_BLOCK_SIZE = 32
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty(X.shape, dtype=torch.float8_e4m3fn, device=X.device)
        y_scale = torch.empty((*X.shape[:-1], (X.shape[-1] + MXFP8_BLOCK_SIZE - 1) // MXFP8_BLOCK_SIZE),
                              dtype=torch.float8_e8m0fnu, device=X.device)
        opnode = OpNode.from_capture(
            op_name="rms_norm_dynamic_mxfp8",
            inputs=[X, Gamma],
            outputs=[y, y_scale],
            kernel_bundle=_kernel_bundle,
            attrs={'epsilon': epsilon,}
        )
        return ctx.record(opnode)

    return blockrt_ops.rms_norm_dynamic_mxfp8(X, Gamma, epsilon)
