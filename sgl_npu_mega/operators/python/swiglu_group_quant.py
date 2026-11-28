"""swiglu_group_quant — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops
from .moe_tiling import expert_tile_count

SWIGLU_GROUP_QUANT = OpType.register("SWIGLU_GROUP_QUANT")


@register("mk_ascendc", op_type=SWIGLU_GROUP_QUANT, kernel_type=KernelType.AscendC_VEC)
class SwigluGroupQuantOp(AscendCOp):
    schema = "swiglu_group_quant(Tensor x, Tensor group_list, Tensor expert_depend, int dim=-1, int expert_num=256, int block_in=32) -> (Tensor, Tensor,Tensor,Tensor)"
    kernel = "swiglu_group_quant"

    def capture(self, x: Tensor, group_list: Tensor, expert_depend: Tensor, dim: int = -1, expert_num: int = 256, block_in: int = 32):
        dim2 = 2
        y = torch.empty(x.shape[0], int(x.shape[1] / 2),
                          dtype=torch.float8_e4m3fn, device=x.device)
        output_dim = x.shape[1] // 2
        scale_blocks = (output_dim + block_in - 1) // block_in
        scale_pairs = (scale_blocks + 1) // 2
        yScale = torch.empty([x.shape[0], scale_pairs, dim2],
                                  dtype=torch.float8_e8m0fnu, device=x.device)
        yOrigin = torch.empty(x.shape[0], int(x.shape[1] / 2),
                                  dtype=torch.bfloat16, device=x.device)
        expert = torch.empty_like(expert_depend, dtype=torch.int64, device=x.device)
        return CaptureResult(inputs=[x, group_list, expert_depend], outputs=[y, yScale, yOrigin, expert], options={"attrs": {'expert_tile_count': expert_tile_count(int(group_list.shape[0]))}})

    def eager(self, x: Tensor, group_list: Tensor, expert_depend: Tensor, dim: int = -1, expert_num: int = 256, block_in: int = 32):
        return blockrt_ops.swiglu_group_quant(x, group_list, expert_depend)
