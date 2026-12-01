import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu


class MoeEPCommunication(nn.Module):
    """Coarse Dispatch/Combine around local expert computation."""

    def __init__(self, ep_size, ep_rank):
        super().__init__()
        self.ep_size = ep_size
        self.ep_rank = ep_rank

    def forward(self, expanded_x, expanded_scale, global_cumsum):
        matrix = torch.ops.mk_ascendc.moe_metadata_exchange(
            global_cumsum, self.ep_rank, self.ep_size
        )
        recv_x, recv_scale, local_cumsum, active = torch.ops.mk_ascendc.moe_dispatch(
            expanded_x, expanded_scale, matrix, self.ep_rank, self.ep_size
        )
        return recv_x, recv_scale, local_cumsum, active, matrix

    def combine(self, local_output, matrix):
        return torch.ops.mk_ascendc.moe_combine(
            local_output, matrix, self.ep_rank, self.ep_size
        )


class MoeInitRouting(nn.Module):
    def __init__(self, num_experts = 256):
        super().__init__()
        
        self.num_experts = num_experts
    def forward(self, x, expert_idx):
        sort_expert_and_token_count, expanded_row_idx, local_expert_cumsum, active_experts = torch.ops.mk_ascendc.moe_sort_expertidx_and_token_count(expert_idx, self.num_experts)
        expended_x, expended_x_scale = torch.ops.mk_ascendc.moe_init_routing(x, expert_idx, expanded_row_idx, sort_expert_and_token_count, self.num_experts)
        return expended_x, expanded_row_idx, local_expert_cumsum, expended_x_scale, active_experts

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


class MoeFinalizeRouting(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip1 = None
        # skip1 is fed to moe_finalize_routing_v2, so its address is baked into
        # the captured graph; cache one buffer per (shape, dtype) instead of
        # re-allocating and freeing a block an older graph still uses.
        self._skip1_cache = {}
        self.skip2 = None
        self.bias = None
        self.user_ws = None

    def forward(self, expanded_x, expanded_row_idx, expert_idx, scales, skip1=None):
        if skip1 is None:
            skip1_shape = (scales.shape[0], expanded_x.shape[1])
            _skip1_key = (skip1_shape, expanded_x.dtype, expanded_x.device)
            cached = self._skip1_cache.get(_skip1_key)
            if cached is None:
                cached = torch.zeros(
                    skip1_shape, dtype=expanded_x.dtype, device=expanded_x.device
                )
                self._skip1_cache[_skip1_key] = cached
            self.skip1 = cached
        if self.skip2 is None:
            self.skip2 = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype).npu()
        if self.bias is None:
            self.bias = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype).npu()
        if self.user_ws is None:
            self.user_ws = torch.empty(64 * 1024 * 1024, dtype=expanded_x.dtype).npu()

        return torch.ops.mk_ascendc.moe_finalize_routing_v2(
            expanded_x, expanded_row_idx,
            self.skip1 if skip1 is None else skip1, self.skip2,
            self.bias, scales,
            expert_idx,
            self.user_ws, round_routed_before_skip=True)
