import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu


class MoeGating(nn.Module):
    def __init__(self, prefix = "", topk = 8, dtype = torch.bfloat16, hidden_size = 2048, num_experts = 256, with_bias = False):
        super().__init__()
        self.topk = topk
        self.prefix = prefix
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
        if self.e_score_correction_bias is None:
            self.e_score_correction_bias = torch.zeros(
                self.num_experts, dtype=torch.float32, device=x.device)
        # SGLang rounds the projection in its public dtype before the FP32 top-k.
        # 路由投影沿用 SGLang 的输出精度，在 top-k 入口再提升到 FP32。
        router_logits = F.linear(x, self.weight)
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
        if router_input.dtype == torch.float32:
            router_input = torch_npu.npu_dtype_cast(router_input, torch.bfloat16)
        weights, expert_ids, _ = torch_npu.npu_moe_gating_top_k(
            torch_npu.npu_dtype_cast(router_input, torch.float32), self.topk,
            bias=self.e_score_correction_bias, k_group=1, group_count=1, group_select_mode=1,
            renorm=1, norm_type=1,
        )
        # Match native dispatch's BF16 rounding while keeping the fused finalize ABI FP32.
        # 与原生派发保持相同的 BF16 舍入，融合 finalize 仍接收 FP32 权重。
        weights = torch_npu.npu_dtype_cast(weights, torch.bfloat16)
        return torch_npu.npu_dtype_cast(weights, torch.float32), expert_ids
