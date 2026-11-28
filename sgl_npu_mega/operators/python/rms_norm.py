"""rms_norm — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

RMSNorm = OpType.register("RMSNorm")


@register("mk_ascendc", op_type=RMSNorm, kernel_type=KernelType.AscendC_VEC)
class RmsNormOp(AscendCOp):
    schema = "rms_norm(Tensor x, Tensor gamma, float epsilon=1e-5) -> Tensor"
    kernel = "rms_norm_forward"
    kernel_object = "rms_norm"

    def capture(self, x: Tensor, gamma: Tensor, epsilon: float = 1e-5):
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
        return CaptureResult(inputs=[x, gamma], outputs=[out], options={"attrs": {'head_dim': 0, 'num_heads': 0, 'epsilon': float(epsilon)}})

    def eager(self, x: Tensor, gamma: Tensor, epsilon: float = 1e-5):
        return blockrt_ops.rms_norm(x, gamma, epsilon)
