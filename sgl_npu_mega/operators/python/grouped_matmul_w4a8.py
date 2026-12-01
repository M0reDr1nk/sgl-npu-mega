"""``grouped_matmul_w4a8`` — AscendC W4A8 grouped matmul (capture-only)."""

import os

import torch
from torch import Tensor

from blade.graph.ops import (
    AscendCOp,
    CaptureResult,
    KernelBundle,
    KernelType,
    OpType,
    register,
)
from blade.graph.constants import kernel_object_path

from .moe_tiling import expert_tile_count

GROUPEDMATMULW4A8 = OpType.register("GROUPEDMATMULW4A8")

_KERNEL_O = kernel_object_path("grouped_matmul_w4a8")
_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="tiled_grouped_matmul_w4a8",
    op_type=GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)
_down_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="tiled_grouped_matmul_w4a8_down",
    op_type=GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)


@register("mk_ascendc", op_type=GROUPEDMATMULW4A8, kernel_type=KernelType.AscendC_MIX)
class GroupedMatmulW4A8Op(AscendCOp):
    schema = "grouped_matmul_w4a8(Tensor x, Tensor w, Tensor group_list, Tensor scale_a, Tensor scale_b, Tensor active_experts, Tensor expert_depend, int num_experts, int tile_n, bool gate_up = False) -> (Tensor, Tensor)"
    kernel = "tiled_grouped_matmul_w4a8"
    kernel_object = "grouped_matmul_w4a8"

    def capture(
        self,
        x: Tensor,
        w: Tensor,
        group_list: Tensor,
        scale_a: Tensor,
        scale_b: Tensor,
        active_experts: Tensor,
        expert_depend: Tensor,
        num_experts: int,
        tile_n: int = 256,
        gate_up: bool = False,
    ):
        M = x.shape[0]
        if w.ndim != 5:
            raise RuntimeError(f"Grouped W4A8 weight must be 5D, got shape={tuple(w.shape)}")
        if x.shape[1] % 2 != 0:
            raise RuntimeError(f"Grouped W4A8 requires even activation K, got K={x.shape[1]}")
        # Restore logical NZ shape while retaining packed allocation.
        logical_w_shape = [
            int(w.shape[0]),
            int(w.shape[1]) * 2,
            int(w.shape[2]),
            int(w.shape[3]),
            int(w.shape[4]),
        ]
        logical_k = logical_w_shape[1] * logical_w_shape[4]
        N = logical_w_shape[2] * logical_w_shape[3]
        if logical_k != x.shape[1]:
            raise RuntimeError(
                "Grouped W4A8 logical weight K does not match activation K: "
                f"physical_shape={tuple(w.shape)}, "
                f"logical_shape={tuple(logical_w_shape)}, activation_k={x.shape[1]}"
            )
        expected_packed_bytes = w.shape[0] * (x.shape[1] // 2) * N
        if w.numel() * w.element_size() != expected_packed_bytes:
            raise RuntimeError(
                "Grouped W4A8 physical storage size mismatch: "
                f"physical_shape={tuple(w.shape)}, "
                f"bytes={w.numel() * w.element_size()}, "
                f"expected_bytes={expected_packed_bytes}"
            )
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        expert = torch.empty_like(group_list, device=x.device)
        split_down_n = not gate_up and os.getenv("MK_GLM52_DOWN_N_SPLIT", "0") == "1"
        op_name = (
            "tiled_grouped_matmul_gateup_w4a8" if gate_up
            else "tiled_grouped_matmul_down_nsplit_w4a8" if split_down_n
            else "tiled_grouped_matmul_down_w4a8"
        )
        return CaptureResult(
            inputs=[x, w, group_list, scale_a, scale_b, active_experts, expert_depend],
            outputs=[out, expert],
            options={
                "op_name": op_name,
                "kernel_bundle": _down_kernel_bundle if split_down_n else _kernel_bundle,
                "attrs": {
                    "independent_expert_tiles": split_down_n,
                    "num_experts": num_experts,
                    "tile_n": tile_n,
                    "expert_tile_count": (
                        min(int(w.shape[0]), 32) if split_down_n
                        else expert_tile_count(int(w.shape[0]))
                    ),
                },
                "input_shape_overrides": {1: logical_w_shape},
            },
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("grouped_matmul_w4a8: eager mode not available — use DAG capture.")


@torch.library.impl_abstract("mk_ascendc::grouped_matmul_w4a8")
def _meta_grouped_matmul_w4a8(
    x, w, group_list, scale_a, scale_b, active_experts, expert_depend,
    num_experts, tile_n, gate_up=False,
):
    M, N = x.shape[0], w.shape[2] * w.shape[3]
    return x.new_empty(M, N, dtype=torch.float16)
