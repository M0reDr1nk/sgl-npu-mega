"""Fused GLM-5.2 routed gate-up GMM and SwiGLU MX quantization."""

import os
from typing import Tuple

import torch
from torch import Tensor

from blockrt.constants import kernel_object_path
from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.runtime.registry import _get_capture_context

from .moe_tiling import expert_tile_count


@torch.library.impl_abstract("mk_ascendc::grouped_matmul_w4a8_swiglu_quant")
def _meta_grouped_matmul_w4a8_swiglu_quant(
    x, w, group_list, scale_a, scale_b, active_experts, expert_depend,
    num_experts, tile_n=256,
):
    del scale_a, scale_b, active_experts, num_experts, tile_n
    gate_up_n = w.shape[2] * w.shape[3]
    output_n = gate_up_n // 2
    gate_up = x.new_empty((x.shape[0], gate_up_n), dtype=torch.bfloat16)
    y = x.new_empty((x.shape[0], output_n), dtype=torch.float8_e4m3fn)
    scale_pairs = ((output_n + 31) // 32 + 1) // 2
    y_scale = x.new_empty(
        (x.shape[0], scale_pairs, 2), dtype=torch.float8_e8m0fnu)
    y_origin = x.new_empty((x.shape[0], output_n), dtype=torch.bfloat16)
    expert = group_list.new_empty(expert_depend.shape, dtype=torch.int64)
    return gate_up, y, y_scale, y_origin, expert


_kernel_bundle = KernelBundle(
    kernel_fn=kernel_object_path("grouped_matmul_w4a8"),
    kernel_name="tiled_grouped_matmul_w4a8_swiglu",
    op_type=OpType.GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)

_ub_kernel_bundle = KernelBundle(
    kernel_fn=kernel_object_path("grouped_matmul_w4a8"),
    kernel_name="tiled_grouped_matmul_w4a8_swiglu_ub",
    op_type=OpType.GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_grouped_matmul_w4a8_swiglu_quant(
    x: Tensor,
    w: Tensor,
    group_list: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    active_experts: Tensor,
    expert_depend: Tensor,
    num_experts: int,
    tile_n: int = 256,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    ctx = _get_capture_context()
    if ctx is None:
        raise NotImplementedError(
            "grouped_matmul_w4a8_swiglu_quant is available during DAG capture only"
        )
    if w.ndim != 5:
        raise RuntimeError(
            f"Grouped W4A8 weight must be 5D, got shape={tuple(w.shape)}"
        )
    if x.shape[1] % 2 != 0:
        raise RuntimeError(
            f"Grouped W4A8 requires even activation K, got K={x.shape[1]}"
        )

    logical_w_shape = [
        int(w.shape[0]),
        int(w.shape[1]) * 2,
        int(w.shape[2]),
        int(w.shape[3]),
        int(w.shape[4]),
    ]
    logical_k = logical_w_shape[1] * logical_w_shape[4]
    gate_up_n = logical_w_shape[2] * logical_w_shape[3]
    if logical_k != x.shape[1]:
        raise RuntimeError(
            "Grouped W4A8 logical weight K does not match activation K: "
            f"logical_k={logical_k}, activation_k={x.shape[1]}"
        )
    if gate_up_n % 2 != 0:
        raise RuntimeError(f"Gate-up output N must be even, got N={gate_up_n}")

    output_n = gate_up_n // 2
    gate_up = torch.empty(
        (x.shape[0], gate_up_n), dtype=torch.bfloat16, device=x.device)
    y = torch.empty(
        (x.shape[0], output_n), dtype=torch.float8_e4m3fn, device=x.device)
    scale_pairs = ((output_n + 31) // 32 + 1) // 2
    y_scale = torch.empty(
        (x.shape[0], scale_pairs, 2),
        dtype=torch.float8_e8m0fnu,
        device=x.device,
    )
    y_origin = torch.empty(
        (x.shape[0], output_n), dtype=torch.bfloat16, device=x.device)
    expert = torch.empty_like(expert_depend, dtype=torch.int64, device=x.device)

    ub_fusion = os.getenv("MK_GLM52_FUSED_GATEUP_UB", "1") == "1"
    if ub_fusion and (x.shape[1] % 64 or output_n % 64):
        raise ValueError("UB-fused gate/up requires K and SwiGLU width aligned to 64")
    attrs = {
        "num_experts": num_experts,
        "tile_n": tile_n,
        "expert_tile_count": expert_tile_count(int(w.shape[0])),
    }
    if ub_fusion:
        from ascendmk_rt import TENSOR_DUMP_ENABLED
        attrs = {
            "num_experts": num_experts,
            "fused_tile_count": min(32, int(x.shape[0]) * ((output_n + 255) // 256)),
            "dump_intermediates": int(TENSOR_DUMP_ENABLED),
            "balance_gate_tail": (
                int(os.getenv("MK_NIGHT_EXPERT_TAIL") == "1")
                | (int(os.getenv("MK_NIGHT_EXPERT_SMALL_GATING") == "1") << 1)
            ),
        }
    opnode = OpNode.from_capture(
        op_name=("tiled_grouped_matmul_gateup_swiglu_ub_w4a8" if ub_fusion
                 else "tiled_grouped_matmul_gateup_swiglu_w4a8"),
        inputs=[
            x, w, group_list, scale_a, scale_b, active_experts, expert_depend
        ],
        outputs=[gate_up, y, y_scale, y_origin, expert],
        kernel_bundle=_ub_kernel_bundle if ub_fusion else _kernel_bundle,
        attrs=attrs,
        input_shape_overrides={1: logical_w_shape},
    )
    return ctx.record(opnode)
