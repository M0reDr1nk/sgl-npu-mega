"""layer_norm_v4 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

LAYERNORMV4 = OpType.register("LAYERNORMV4")


@register("mk_ascendc", op_type=LAYERNORMV4, kernel_type=KernelType.AscendC_VEC)
class LayerNormVOp(AscendCOp):
    schema = "layer_norm_v4(Tensor x, Tensor normalized_shape, Tensor gamma, Tensor beta, float epsilon=1e-5) -> (Tensor, Tensor, Tensor)"
    kernel = "mega_layer_norm_v4_a5"
    kernel_object = "layer_norm_v4_a5"

    def capture(self, X: Tensor, Normalized_shape: Tensor, Gamma: Tensor, Beta: Tensor, epsilon: float = 1e-5):
        y = torch.empty_like(X)
        mean = torch.empty(X.shape[0], 1, dtype=torch.float32, device=X.device)
        rstd = torch.empty(X.shape[0], 1, dtype=torch.float32, device=X.device)
        return CaptureResult(inputs=[X, Normalized_shape, Gamma, Beta], outputs=[y, mean, rstd], options={"attrs": {'epsilon': epsilon}})

    def eager(self, X: Tensor, Normalized_shape: Tensor, Gamma: Tensor, Beta: Tensor, epsilon: float = 1e-5):
        return blockrt_ops.layer_norm_v4(X, Normalized_shape, Gamma, Beta, epsilon)
