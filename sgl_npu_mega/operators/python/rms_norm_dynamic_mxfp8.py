"""rms_norm_dynamic_mxfp8 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

RMSNORMDYNAMICMXFP8 = OpType.register("RMSNORMDYNAMICMXFP8")


@register("mk_ascendc", op_type=RMSNORMDYNAMICMXFP8, kernel_type=KernelType.AscendC_VEC)
class RmsNormDynamicMxfpOp(AscendCOp):
    schema = "rms_norm_dynamic_mxfp8(Tensor x, Tensor gamma, float epsilon=1e-5) -> (Tensor, Tensor)"
    kernel = "mega_rms_norm_dynamic_mxfp8"
    kernel_object = "rms_norm_dynamic_mxfp8"

    def capture(self, X: Tensor, Gamma: Tensor, epsilon: float = 1e-5):
        MXFP8_BLOCK_SIZE = 32
        y = torch.empty(X.shape, dtype=torch.float8_e4m3fn, device=X.device)
        y_scale = torch.empty((*X.shape[:-1], (X.shape[-1] + MXFP8_BLOCK_SIZE - 1) // MXFP8_BLOCK_SIZE),
                              dtype=torch.float8_e8m0fnu, device=X.device)
        return CaptureResult(inputs=[X, Gamma], outputs=[y, y_scale], options={"attrs": {'epsilon': epsilon}})

    def eager(self, X: Tensor, Gamma: Tensor, epsilon: float = 1e-5):
        return blockrt_ops.rms_norm_dynamic_mxfp8(X, Gamma, epsilon)
