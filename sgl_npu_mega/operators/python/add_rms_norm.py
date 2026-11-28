"""``add_rms_norm`` — AscendC fused residual add + RMSNorm."""

from math import prod

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ADDRMSNORM = OpType.register("ADDRMSNORM")


@register("mk_ascendc", op_type=ADDRMSNORM, kernel_type=KernelType.AscendC_VEC)
class AddRmsNormOp(AscendCOp):
    schema = "add_rms_norm(Tensor x1, Tensor x2, Tensor gamma, float epsilon=1e-5) -> (Tensor, Tensor, Tensor)"
    kernel = "add_rms_norm"

    def capture(self, x1: Tensor, x2: Tensor, gamma: Tensor, epsilon: float = 1e-5):
        out = torch.empty_like(x1)
        # One FP32 reciprocal standard deviation per row. BF16 would provide
        # only half of the storage and let the kernel write past the buffer.
        rstd = torch.empty((x1.shape[0], 1), dtype=torch.float32, device=x1.device)
        assert x1.dtype == x2.dtype
        residual = torch.empty_like(x1, dtype=x1.dtype)
        return CaptureResult(
            inputs=[x1, x2, gamma],
            outputs=[out, residual, rstd],
            options={"attrs": {"epsilon": float(epsilon)}},
        )

    def eager(self, x1: Tensor, x2: Tensor, gamma: Tensor, epsilon: float = 1e-5):
        return blockrt_ops.add_rms_norm(x1, x2, gamma, epsilon)


@torch.library.register_fake("mk_ascendc::add_rms_norm")
def _fake_add_rms_norm(x1, x2, gamma, epsilon=1e-5):
    # The op must be defined before its fake implementation is registered.
    rows = prod(x1.shape[:-1])
    return (
        torch.empty_like(x1),
        torch.empty_like(x1),
        x1.new_empty((rows, 1), dtype=torch.float32),
    )
