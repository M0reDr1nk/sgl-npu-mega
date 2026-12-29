"""MoE gating and expert-routing helpers for the GLM-5.2 native model."""

import torch
from torch import nn
import torch_npu


class MoeGating(nn.Module):
    """Top-k router gating for MoE layers using the native ``MoeGatingTopK`` flow."""

    def __init__(
        self,
        prefix="",
        topk=8,
        dtype=torch.bfloat16,
        hidden_size=2048,
        num_experts=256,
        with_bias=False,
        routed_scaling_factor=1.0,
    ):
        super().__init__()
        self.topk = topk
        self.prefix = prefix
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.e_score_correction_bias = None
        if with_bias:
            # The gate adds its bias to the FP32 router scores.
            self.e_score_correction_bias = nn.Parameter(
                torch.zeros(num_experts, dtype = torch.float32)
            )
        w_shape = [num_experts, hidden_size]
        self.weight = nn.Parameter(
            torch.empty(w_shape, dtype=dtype),
            requires_grad=False,
        )
        self.num_experts = num_experts

    def forward(self, x, *, expert_pool_votes=None):
        """Compute router logits and return top-k ids and normalized weights."""
        if self.e_score_correction_bias is None:
            self.e_score_correction_bias = torch.zeros(
                self.num_experts, dtype=torch.float32, device=x.device)
        # Output FP32 logits directly from MatMulV3 so MoeGatingTopK consumes
        # them without a serial single-core BF16->FP32 Cast.
        router_logits = torch.ops.aten.mm.dtype(x, self.weight.t(), out_dtype=torch.float32)
        weights, expert_ids = self._route(router_logits, self.e_score_correction_bias)
        if expert_pool_votes is None:
            return weights, expert_ids

        from sgl_npu_mega.operators.ascendc.expert_pool import pool_bias, select_restricted

        restricted_bias = pool_bias(expert_ids, expert_pool_votes, self.e_score_correction_bias)
        restricted_weights, restricted_ids = self._route(router_logits, restricted_bias)
        return select_restricted(
            weights, expert_ids, restricted_weights, restricted_ids, expert_pool_votes, restricted_bias
        )

    def _route(self, router_input, bias):
        weights, expert_ids, _ = torch_npu.npu_moe_gating_top_k(
            router_input, self.topk, bias=bias, k_group=1, group_count=1, group_select_mode=1,
            renorm=1, norm_type=1, routed_scaling_factor=self.routed_scaling_factor,
        )
        return weights, expert_ids
