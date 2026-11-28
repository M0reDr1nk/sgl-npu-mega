"""``grouped_matmul_w4a8`` — AscendC W4A8 grouped matmul (FP8 × FP4 → FP16).

Under DAG capture records an ``OpNode`` carrying the pre-compiled kernel
bundle.  Eager mode is **not** supported (no ``blockrt_ops`` pybind exists).

Requires Ascend 950 (Catlass ``MmadA8W4Mx``).
"""

import os
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType
from blade.graph.capture.registry import _get_capture_context

from blade.graph.constants import kernel_object_path
from .moe_tiling import expert_tile_count


# ── Meta (abstract) impl for PT2 shape inference ──────────────────────────
@torch.library.impl_abstract("mk_ascendc::grouped_matmul_w4a8")
def _meta_grouped_matmul_w4a8(x, w, group_list, scale_a, scale_b, active_experts, expert_depend, num_experts, tile_n, gate_up=False):
    M, N = x.shape[0], w.shape[2] * w.shape[3]
    return x.new_empty(M, N, dtype=torch.float16)


# ── Pre-compiled AscendC kernel .o ──────────────────────────────────────────
_KERNEL_O = kernel_object_path("grouped_matmul_w4a8")
_KERNEL_NAME = "tiled_grouped_matmul_w4a8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)

_down_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name="tiled_grouped_matmul_w4a8_down",
    op_type=OpType.GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_grouped_matmul_w4a8(
    x: Tensor,
    w: Tensor,
    group_list: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    active_experts: Tensor,
    expert_depend: Tensor,
    num_experts: int,
    tile_n: int = 256,
    gate_up: bool = False
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC W4A8 grouped matmul.

    Args:
        x:          Activation  [M, K] FP8_E4M3.
        w:          Weights     [num_experts, N, K] packed as Weight4BitnZ (FP4).
        group_list: Expert row  [num_experts] int64 — cumsum of rows per expert.
        scale_a:    Activation  [M, ceil(K/32)] FP8_E8M0 per-block scale.
        scale_b:    Weight      [num_experts, N, ceil(K/32)] FP8_E8M0 scale.
        active_experts: Runtime ``[count, expert_id...]`` table from routing.
        expert_depend: Tile-graph dependency signal from the preceding stage.
        num_experts: Number of experts (groups).
        tile_n:     N-tile size for kernel (default 256).

    Returns:
        y: [M, N] FP16 output.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        M = x.shape[0]
        if w.ndim != 5:
            raise RuntimeError(
                f"Grouped W4A8 weight must be 5D, got shape={tuple(w.shape)}"
            )
        if x.shape[1] % 2 != 0:
            raise RuntimeError(
                f"Grouped W4A8 requires even activation K, got K={x.shape[1]}"
            )

        # The standalone A5 operator describes B with the logical NZ shape
        # [E,K/32,N/16,16,32] while the backing uint8 tensor stores two FP4
        # values per byte and therefore owns only K_blocks/2.  Restore that
        # logical shape for schema/tiling without changing the allocation.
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
                f"logical_shape={tuple(logical_w_shape)}, "
                f"activation_k={x.shape[1]}"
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
        split_down_n = (
            not gate_up and os.getenv("MK_GLM52_DOWN_N_SPLIT", "0") == "1"
        )
        opnode = OpNode.from_capture(
            op_name=(
                "tiled_grouped_matmul_gateup_w4a8" if gate_up else
                "tiled_grouped_matmul_down_nsplit_w4a8" if split_down_n else
                "tiled_grouped_matmul_down_w4a8"
            ),
            inputs=[x, w, group_list, scale_a, scale_b, active_experts, expert_depend],
            outputs=[out, expert],
            kernel_bundle=_down_kernel_bundle if split_down_n else _kernel_bundle,
            attrs={"num_experts": num_experts, "tile_n": tile_n,
                   "expert_tile_count": (
                       min(int(w.shape[0]), 32) if split_down_n
                       else expert_tile_count(int(w.shape[0]))
                   )},
            input_shape_overrides={1: logical_w_shape},
        )
        return ctx.record(opnode)

    raise NotImplementedError(
        "grouped_matmul_w4a8: eager mode not available — use DAG capture."
    )
