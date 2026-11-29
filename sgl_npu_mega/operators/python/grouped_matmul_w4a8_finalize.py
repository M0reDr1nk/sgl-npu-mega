"""W4A8 down GEMM with a UB-local, ordered routing reduction."""

import torch

from blade.graph.ops import (
    AscendCOp,
    CaptureResult,
    KernelBundle,
    KernelType,
    OpType,
    register,
)
from blade.graph.constants import kernel_object_path

from .moe_tiling import fused_down_tile_n

GROUPEDMATMULW4A8 = OpType.register("GROUPEDMATMULW4A8")

_kernel_bundle = KernelBundle(
    kernel_fn=kernel_object_path("grouped_matmul_w4a8"),
    kernel_name="tiled_grouped_matmul_w4a8_finalize_ub",
    op_type=GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)


@register("mk_ascendc", op_type=GROUPEDMATMULW4A8, kernel_type=KernelType.AscendC_MIX)
class GroupedMatmulW4A8FinalizeOp(AscendCOp):
    schema = "grouped_matmul_w4a8_finalize(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, Tensor row_map, Tensor expert_ids, Tensor routing_weights, Tensor? skip, int num_experts, float routed_scale) -> (Tensor, Tensor)"
    kernel = "tiled_grouped_matmul_w4a8_finalize_ub"
    kernel_object = "grouped_matmul_w4a8"

    def capture(
        self,
        x,
        w,
        group_list,
        scale_a,
        scale_b,
        active_experts,
        expert_depend,
        row_map,
        expert_ids,
        routing_weights,
        skip,
        num_experts,
        routed_scale,
    ):
        if w.ndim != 5 or x.ndim != 2 or routing_weights.ndim != 2:
            raise ValueError(
                "W4A8 fused finalize expects X[M,K], packed W[E,Kb,Nb,16,32], weights[T,topk]"
            )
        logical_w = [int(w.shape[0]), int(w.shape[1]) * 2, *map(int, w.shape[2:])]
        n = logical_w[2] * logical_w[3]
        tokens, topk = map(int, routing_weights.shape)
        if (
            logical_w[1] * logical_w[4] != x.shape[1]
            or x.shape[1] % 64
            or n % 16
            or not 1 <= topk <= 16
            or x.shape[0] != tokens * topk
        ):
            raise ValueError(
                "W4A8 fused finalize requires matching K aligned to 64, "
                "N aligned to 16, and topk 1..16"
            )
        if (
            row_map.dtype != torch.int32
            or expert_ids.dtype != torch.int32
            or routing_weights.dtype != torch.float32
            or tuple(row_map.shape) != (tokens * topk,)
            or tuple(expert_ids.shape) != (tokens, topk)
        ):
            raise ValueError(
                "W4A8 fused finalize routing indices must be int32 and weights "
                "FP32 with matching shapes"
            )
        if skip is None:
            skip = x.new_empty((0, n), dtype=torch.bfloat16)
        elif skip.dtype != torch.bfloat16 or tuple(skip.shape) != (tokens, n):
            raise ValueError("W4A8 fused finalize skip must be BF16[T,N]")
        from ascendmk_rt import TENSOR_DUMP_ENABLED

        down = x.new_empty((x.shape[0], n), dtype=torch.bfloat16)
        y = x.new_empty((tokens, n), dtype=torch.bfloat16)
        tile_n = fused_down_tile_n(tokens, n, int(x.shape[1]))
        return CaptureResult(
            inputs=[
                x, w, group_list, scale_a, scale_b, active_experts, expert_depend,
                row_map, expert_ids, routing_weights, skip,
            ],
            outputs=[down, y],
            options={
                "op_name": "tiled_grouped_matmul_finalize_ub_w4a8",
                "kernel_bundle": _kernel_bundle,
                "attrs": {
                    "num_experts": num_experts,
                    "routed_scale": float(routed_scale),
                    "dump_intermediates": int(TENSOR_DUMP_ENABLED),
                    "fused_tile_n": tile_n,
                    "fused_tile_count": min(32, tokens * ((n + tile_n - 1) // tile_n)),
                },
                "input_shape_overrides": {1: logical_w},
            },
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("W4A8 fused finalize requires DAG capture")


@torch.library.impl_abstract("mk_ascendc::grouped_matmul_w4a8_finalize")
def _meta_grouped_matmul_w4a8_finalize(
    x, w, group_list, scale_a, scale_b, active_experts, expert_depend,
    row_map, expert_ids, routing_weights, skip, num_experts, routed_scale,
):
    n = w.shape[2] * w.shape[3]
    return (
        x.new_empty((x.shape[0], n), dtype=torch.bfloat16),
        x.new_empty((routing_weights.shape[0], n), dtype=torch.bfloat16),
    )
