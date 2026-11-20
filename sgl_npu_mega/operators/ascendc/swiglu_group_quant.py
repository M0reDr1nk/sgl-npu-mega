"""``swiglu`` — AscendC SwiGLU activation.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List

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
from .moe_tiling import expert_tile_count
_KERNEL_O = kernel_object_path("swiglu_group_quant")
_KERNEL_NAME = "swiglu_group_quant"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.SWIGLU_GROUP_QUANT,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_swiglu_group_quant(x: Tensor, group_list: Tensor, expert_depend: Tensor, dim: int = -1, expert_num: int = 256, block_in: int = 32) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Capture-aware AscendC swiglu with expert-based tiling.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_swiglu`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.

    Args:
        x:            Activation  [M, 2*D] BF16 (gate + up concatenated).
        group_list:   Expert cumsum row counts [num_experts] int64 — determines
                      per-expert row boundaries for expert-based tiling.
        expert_depend: Expert dependency signal from previous op [num_experts].
        dim:          Dimension to split for SwiGLU (default -1).
        expert_num:   Number of experts (default 256).
        block_in:     MX quant block size (default 32).
    """
    dim2 = 2
    ctx = _get_capture_context()
    if ctx is not None:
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
        opnode = OpNode.from_capture(
            op_name="swiglu_group_quant",
            inputs=[x, group_list, expert_depend],
            outputs=[y, yScale, yOrigin, expert],
            kernel_bundle=_kernel_bundle,
            attrs={"expert_tile_count": expert_tile_count(
                int(group_list.shape[0])
            )},
        )
        return ctx.record(opnode)

    return blockrt_ops.swiglu_group_quant(x, group_list, expert_depend)
