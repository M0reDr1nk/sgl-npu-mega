"""MXFP8 quantized linear layer for W4A8 MLP.

Weights are loaded from 4-bit checkpoint (stored as MX4 or other W4 format)
and dequantized to FP8 during loading.  Activations are dynamically quantized
to FP8 by ``npu_rms_norm_dynamic_mx_quant`` (fused with the preceding layer-norm) or
by a standalone ``dynamic_quant_mxfp8`` operator.

Forward::

    x_fp8 (FP8)  → npu_quant_matmul → y (FP32/BF16)
    w_fp8 (FP8)  ↑
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


def mxfp8_projection(x, weight, input_scale, weight_scale, output_dtype):
    """Project with a logical [K,N] weight and [K/64,N,2] E8M0 scales."""
    import torch_npu

    orig_shape = x.shape
    if x.ndim != 2:
        x = x.reshape(-1, orig_shape[-1])
    groups = x.shape[1] // 64
    if input_scale.shape != (x.shape[0], groups, 2):
        input_scale = input_scale.reshape(x.shape[0], groups, 2)
    out = torch.ops.npu.npu_quant_matmul(
        x, weight, weight_scale, pertoken_scale=input_scale,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=output_dtype, group_sizes=[1, 1, 32],
    )
    return out if len(orig_shape) == 2 else out.reshape(*orig_shape[:-1], weight.shape[1])


class MXFP8Linear(nn.Module):
    """Linear layer with MXFP8 weights and FP8 * FP8 matmul.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        block_size: MX block size for quantization (default 32).
    """
    def __init__(self, in_features: int, out_features: int, block_size: int = 32,
                 is_gate_up: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_gate_up = is_gate_up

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
        """Return BF16 projections for FP8 activations and their E8M0 scales.

        The leading dimensions follow x. A fused gate/up projection returns
        twice out_features in the last dimension.
        """
        weight_scale = self.weight_scale.reshape(self.weight.shape[0], -1, 2)
        return mxfp8_projection(
            x, self.weight.t(), x_scale, weight_scale.transpose(0, 1), torch.bfloat16,
        )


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
