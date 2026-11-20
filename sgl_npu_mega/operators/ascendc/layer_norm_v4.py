"""``layer_norm_v4`` — AscendC kernel.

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
_KERNEL_O = kernel_object_path("layer_norm_v4_a5")
_KERNEL_NAME = "mega_layer_norm_v4_a5"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.LAYERNORMV4,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_layer_norm_v4(
        X: Tensor, Normalized_shape: Tensor, Gamma: Tensor, Beta: Tensor, epsilon: float = 1e-5
) -> Tensor:
    """Capture-aware AscendC layer_norm_v4.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty_like(X)
        mean = torch.empty(X.shape[0], 1, dtype=torch.float32, device=X.device)
        rstd = torch.empty(X.shape[0], 1, dtype=torch.float32, device=X.device)
        opnode = OpNode.from_capture(
            op_name="layer_norm_v4",
            inputs=[X, Normalized_shape, Gamma, Beta],
            outputs=[y, mean, rstd],
            kernel_bundle=_kernel_bundle,
            attrs={'epsilon': epsilon,}
        )
        return ctx.record(opnode)

    return blockrt_ops.layer_norm_v4(X, Normalized_shape, Gamma, Beta, epsilon)
