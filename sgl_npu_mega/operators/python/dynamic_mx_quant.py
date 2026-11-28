"""dynamic_mx_quant — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

DYNAMICMXQUANT = OpType.register("DYNAMICMXQUANT")


@register("mk_ascendc", op_type=DYNAMICMXQUANT, kernel_type=KernelType.AscendC_VEC)
class DynamicMxQuantOp(AscendCOp):
    schema = "dynamic_mx_quant(Tensor x) -> (Tensor, Tensor)"
    kernel = "tiled_dynamic_mx_quant_mk"
    kernel_object = "dynamic_mx_quant"

    def capture(self, x: Tensor):
        *batch_dims, D = x.shape
        y = torch.empty(*batch_dims, D, dtype=torch.float8_e4m3fn, device=x.device)
        blocks_per_row = (D + 31) // 32
        scale_dim = (blocks_per_row + 1) // 2
        scale = torch.empty(
            *batch_dims, scale_dim, 2,
            dtype=torch.float8_e8m0fnu, device=x.device,
        )
        return CaptureResult(inputs=[x], outputs=[y, scale])

    def eager(self, x: Tensor):
        return blockrt_ops.dynamic_mx_quant(x)
