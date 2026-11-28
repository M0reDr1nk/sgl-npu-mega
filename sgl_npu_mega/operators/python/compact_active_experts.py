"""Compact a dense per-expert count vector into active expert ids.

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class CompactActiveExpertsOp(AscendCOp):
    schema = "compact_active_experts(Tensor expert_counts) -> Tensor"
    kernel = "compact_active_experts"

    def capture(self, expert_counts: Tensor):
        active_experts = torch.empty(
            expert_counts.shape[0] + 1,
            dtype=torch.int32,
            device=expert_counts.device,)
        return CaptureResult(inputs=[expert_counts], outputs=[active_experts])

    def eager(self, expert_counts: Tensor):
        return blockrt_ops.compact_active_experts(expert_counts)
