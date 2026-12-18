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

    def forward(self, x, router_logits_override=None):
        """Compute router logits and return top-k ids and normalized weights."""
        if self.e_score_correction_bias is None:
            self.e_score_correction_bias = torch.zeros(
                self.num_experts, dtype=torch.float32, device=x.device)
        # Output FP32 logits directly from MatMulV3 so MoeGatingTopK consumes
        # them without a serial single-core BF16->FP32 Cast.
        router_logits = torch.ops.aten.mm.dtype(x, self.weight.t(), out_dtype=torch.float32)
        self._alignment_router_logits = router_logits
        router_input = router_logits
        if router_logits_override is not None:
            if (
                router_logits_override.shape != router_logits.shape
                or router_logits_override.device != router_logits.device
            ):
                raise ValueError(
                    "MoE router override metadata mismatch: "
                    f"computed={router_logits.shape}/{router_logits.dtype}/"
                    f"{router_logits.device}, override={router_logits_override.shape}/"
                    f"{router_logits_override.dtype}/{router_logits_override.device}"
                )
            if router_logits_override.dtype != torch.float32:
                raise ValueError(
                    "MoE router override must be float32 for moe_gating_topk, "
                    f"got {router_logits_override.dtype}"
                )
            router_input = router_logits_override
        weights, expert_ids, _ = torch_npu.npu_moe_gating_top_k(
            router_input, self.topk,
            bias=self.e_score_correction_bias, k_group=1, group_count=1, group_select_mode=1,
            renorm=1, norm_type=1, routed_scaling_factor=self.routed_scaling_factor,
        )
        return weights, expert_ids
