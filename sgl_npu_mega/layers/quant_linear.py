"""MXFP8 quantized linear layer for W4A8 MLP.

Weights are loaded from 4-bit checkpoint (stored as MX4 or other W4 format)
and dequantized to FP8 during loading.  Activations are dynamically quantized
to FP8 by ``rms_norm_dynamic_mxfp8`` (fused with the preceding layer-norm) or
by a standalone ``dynamic_quant_mxfp8`` operator.

Forward::

    x_fp8 (FP8)  → matmul_mxfp8 → y (FP32/BF16)
    w_fp8 (FP8)  ↑
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class MXFP8Linear(nn.Module):
    """Linear layer with MXFP8 weights and FP8 * FP8 matmul.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        block_size: MX block size for quantization (default 32).
        total_tiles: Total tile count hint passed to the C++ TilingFunc via
            ``attrs["tile_count"]``.  ``-1`` (default) lets C++ compute the
            tile count internally; ``>= 1`` overrides it.
    """
    def __init__(self, in_features: int, out_features: int, block_size: int = 32, is_gate_up = False, total_tiles: int = -1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_gate_up = is_gate_up
        self.total_tiles = total_tiles

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(
                actual_out,
                in_features,
                dtype=torch.float8_e4m3fn
            ),
            requires_grad=False,
        )
        # Per-block scale (e8m0) — blocks run along the K (in_features) dimension,
        # NOT out_features.  n_blocks = K_bytes / block_size.
        n_blocks = (in_features + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(actual_out, n_blocks, dtype=torch.uint8),
            requires_grad=False,
        )

    def forward(self, x: Tensor, x_scale: Tensor) -> Tensor:
        """Forward: FP8 * FP8 matmul → BF16 output.

        Args:
            x: Input activation already in FP8 (e.g. from rms_norm_dynamic_mxfp8).
               Shape ``[*, in_features]``.

        Returns:
            BF16 tensor of shape ``[*, out_features]``.
        """
        orig_shape = x.shape
        out = torch.ops.mk_ascendc.matmul_mxfp8_colmajor(
            x, self.weight, x_scale, self.weight_scale, self.total_tiles
        )
        #print(f"MXFP8Linear{out.shape=}", flush=True)
        return out.reshape(*orig_shape[:-1], -1)


class W4A8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, blk_in: int = 16, blk_out: int = 16, is_gate_up = False, total_tiles: int = -1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_gate_up = is_gate_up
        self.total_tiles = total_tiles

        # Weights stored as FP4 packed uint8 (1 byte = 2 FP4 elements).
        # `in_features` is the K dimension in BYTES (i.e. after dynamic_mx_quant
        # halves the element count: K_bytes = K_elements // 2).
        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(
                int(in_features // blk_in // 2),
                int(actual_out // blk_out),
                blk_out,
                blk_in,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        # Per-block scale (e8m0) — blocks run along the K (in_features) dimension,
        # NOT out_features.  n_blocks = K_bytes / block_size.
        n_blocks = (in_features + blk_in - 1) // blk_in
        self.weight_scale = nn.Parameter(
            torch.empty(actual_out, int(n_blocks / 2), 2, dtype=torch.uint8),
            requires_grad=False,
        )

    def forward(self, x: Tensor, x_scale: Tensor) -> Tensor:
        """Forward: FP8 * FP8 matmul → BF16 output.

        Args:
            x: Input activation already in FP8 (e.g. from rms_norm_dynamic_mxfp8).
               Shape ``[*, in_features]``.

        Returns:
            BF16 tensor of shape ``[*, out_features]``.
        """
        orig_shape = x.shape
        #print(f"[W4A8Linear]{self.weight.shape=}")
        # Reuse the verified dense W4A8 path. batchmatmul restores the logical
        # K-block dimension (physical FP4x2 storage has K_blocks/2) through an
        # input-shape override before invoking matmulA5_w4a8.
        out = torch.ops.mk_ascendc.batchmatmul(
            x, self.weight, x_scale, self.weight_scale, self.total_tiles
        )
        #print(f"MXFP8Linear{out.shape=}", flush=True)
        return out.reshape(*orig_shape[:-1], -1)
         


class MXFP8GroupedLinear(nn.Module):
    """Grouped (MoE) linear with MXFP8 weights.

    For use with ``grouped_matmul`` — weights are ``[num_experts, out, in]``
    in FP8 format.
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        block_size: int = 32,
        is_gate_up: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.is_gate_up = is_gate_up

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(num_experts, actual_out, in_features, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        n_blocks = (actual_out + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(num_experts, n_blocks, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )

    def forward(self, x: Tensor, expert_idx: Tensor) -> Tensor:
        """Forward with grouped_matmul, dequantizing weights on the fly.

        TODO: Replace with ``grouped_matmul_mxfp8`` once available.
        """
        w_bf16 = self.weight.to(torch.bfloat16)
        return torch.ops.mk_ascendc.grouped_matmul(x, w_bf16, expert_idx)

class W4A8GroupedLinear(nn.Module):
    """Grouped (MoE) linear with W4A8 weights.

    For use with ``grouped_matmul`` — weights are ``[num_experts, out, in]``
    in FP8 format.
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        block_in: int = 32,
        block_out: int = 16,
        is_gate_up: bool = False
    ):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.block_in = block_in
        self.block_out = block_out
        self.is_gate_up = is_gate_up
        self.num_experts = num_experts

    def forward(self, x: Tensor, expert_idx: Tensor, x_scale: Tensor, ready_expert: Tensor,
                weight: Tensor, weight_scale: Tensor,
                active_experts: Tensor | None = None) -> Tuple[Tensor, Tensor]:
        """Forward with grouped_matmul, dequantizing weights on the fly.
        TODO: Replace with ``grouped_matmul_mxfp8`` once available.
        """

        scale_blocks = (x.shape[1] + self.block_in - 1) // self.block_in
        expected_scale_shape = (x.shape[0], (scale_blocks + 1) // 2, 2)
        if x_scale is None:
            x_scale = torch.ones(
                expected_scale_shape, dtype=torch.float8_e8m0fnu, device=x.device
            )
        if tuple(x_scale.shape) != expected_scale_shape:
            raise RuntimeError(
                "W4A8GroupedLinear activation scale shape mismatch: "
                f"actual={tuple(x_scale.shape)}, expected={expected_scale_shape}, "
                f"activation_shape={tuple(x.shape)}"
            )
        
        if active_experts is None:
            active_experts = ready_expert
        return torch.ops.mk_ascendc.grouped_matmul_w4a8(
            x, weight, expert_idx, x_scale, weight_scale,
            active_experts, ready_expert,
            self.num_experts, self.num_experts, gate_up=self.is_gate_up)

    def forward_swiglu_quant(
        self,
        x: Tensor,
        expert_idx: Tensor,
        x_scale: Tensor,
        ready_expert: Tensor,
        weight: Tensor,
        weight_scale: Tensor,
        active_experts: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run routed gate-up GMM and SwiGLU MX quantization in one tile node."""
        if not self.is_gate_up:
            raise RuntimeError("forward_swiglu_quant requires a gate-up projection")
        scale_blocks = (x.shape[1] + self.block_in - 1) // self.block_in
        expected_scale_shape = (x.shape[0], (scale_blocks + 1) // 2, 2)
        if tuple(x_scale.shape) != expected_scale_shape:
            raise RuntimeError(
                "W4A8GroupedLinear activation scale shape mismatch: "
                f"actual={tuple(x_scale.shape)}, expected={expected_scale_shape}, "
                f"activation_shape={tuple(x.shape)}"
            )
        return torch.ops.mk_ascendc.grouped_matmul_w4a8_swiglu_quant(
            x,
            weight,
            expert_idx,
            x_scale,
            weight_scale,
            active_experts,
            ready_expert,
            self.num_experts,
            self.num_experts,
        )
