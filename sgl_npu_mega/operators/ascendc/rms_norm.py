"""``rms_norm`` — AscendC root-mean-square normalization.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from sgl_npu_mega.operators.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path

_KERNEL_O = kernel_object_path("rms_norm")
_KERNEL_NAME = "rms_norm_forward"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.RMSNorm,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_rms_norm(x: Tensor, gamma: Tensor, epsilon: float = 1e-5) -> Tensor:
    """Capture-aware AscendC rms_norm.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``rms_norm_forward`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        if x.dtype != torch.bfloat16 or gamma.dtype != torch.bfloat16:
            raise ValueError("AscendC rms_norm currently supports bfloat16 only")
        if x.dim() != 2:
            raise ValueError(f"AscendC rms_norm expects a 2D input, got {x.dim()}D")
        if gamma.dim() != 1 or gamma.shape[0] != x.shape[1]:
            raise ValueError(
                f"AscendC rms_norm expects gamma shape [{x.shape[1]}], "
                f"got {tuple(gamma.shape)}"
            )
        out = torch.empty_like(x, dtype=x.dtype)
        opnode = OpNode.from_capture(
            op_name="rms_norm",
            inputs=[x, gamma],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={"head_dim": 0, "num_heads": 0, "epsilon": float(epsilon)},
        )
        return ctx.record(opnode)

    return blockrt_ops.rms_norm(x, gamma, epsilon)
