"""dynamic_quant_v2 — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

DYNAMIC_QUANT_V2 = OpType.register("DYNAMIC_QUANT_V2")


@register("mk_ascendc", op_type=DYNAMIC_QUANT_V2, kernel_type=KernelType.AscendC_VEC)
class DynamicQuantVOp(AscendCOp):
    schema = "dynamic_quant_v2(Tensor x) -> (Tensor, Tensor, Tensor)"
    kernel = "tiled_dynamic_quant_v2_mk"
    kernel_object = "dynamic_quant_v2"

    def capture(self, x: Tensor):
        *batch_dims, D = x.shape
        y = torch.empty(*batch_dims, D, dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty(*batch_dims, dtype=torch.float32, device=x.device)
        offset = torch.empty(*batch_dims, dtype=torch.float32, device=x.device)
        return CaptureResult(inputs=[x], outputs=[y, scale, offset])

    def eager(self, x: Tensor):
        return blockrt_ops.dynamic_quant_v2(x)
