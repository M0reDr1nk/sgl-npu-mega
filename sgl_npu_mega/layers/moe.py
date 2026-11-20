import torch
import torch.nn as nn


class MoeInitRouting(nn.Module):
    def __init__(self, num_experts = 256):
        super().__init__()
        
        self.num_experts = num_experts
    def forward(self, x, expert_idx):
        sort_expert_and_token_count, expanded_row_idx, expanded_expert_idx, active_experts = torch.ops.mk_ascendc.moe_sort_expertidx_and_token_count(expert_idx, self.num_experts)
        expended_x, expended_x_scale = torch.ops.mk_ascendc.moe_init_routing(x, expert_idx, expanded_row_idx, sort_expert_and_token_count, self.num_experts)
        return expended_x, expanded_row_idx, expanded_expert_idx, expended_x_scale, active_experts

class MoeGating(nn.Module):
    def __init__(self, prefix = "", topk = 8, dtype = torch.bfloat16, hidden_size = 2048, num_experts = 256, with_bias = False):
        super().__init__()
        self.topk = topk
        self.prefix = prefix
        assert(topk == 8)
        self.e_score_correction_bias = None
        if with_bias:
            # router_logits is FP32 (matmul_f32_bf16), and moe_gating_topk
            # requires FP32 bias/workspace, so allocate the bias in FP32.
            self.e_score_correction_bias = nn.Parameter(
                torch.zeros(num_experts, dtype = torch.float32)
            )
        # workspace shape must match the router_logits / topk input shape:
        # [num_tokens, num_experts]. The actual tensor is lazily allocated
        # in forward once the batch size is known.
        self.workspace = None
        # self.in_features = hidden_size
        # self.out_features = num_experts
        w_shape = [num_experts, hidden_size]
        self.weight = nn.Parameter(
            torch.empty(w_shape, dtype=dtype),
            requires_grad=False,
        )
        self.num_experts = num_experts
    
    def forward(self, x, router_logits_override=None):
        # The top-k kernel's workspace must have the same shape as the
        # router logits it operates on: [num_tokens, num_experts].
        workspace_shape = (x.shape[0], self.num_experts)
        if self.workspace is None:
            self.workspace = torch.empty(workspace_shape, dtype = torch.float32, device = x.device)
        elif (self.workspace.shape != workspace_shape) or (self.workspace.dtype != torch.float32):
            self.workspace = torch.empty(workspace_shape, dtype = torch.float32, device = x.device)
        if self.e_score_correction_bias is None:
            # self.e_score_correction_bias = torch.zeros(self.num_experts, dtype = x.dtype)
            self.e_score_correction_bias = torch.zeros(x.shape[1], dtype = x.dtype)
        # moe_gating_topk is an FP32-input A5 kernel.  The generic
        # matmul_colmajor path preserves the BF16 activation dtype, so feeding
        # its output to moe_gating_topk makes the kernel reinterpret packed
        # BF16 logits as FP32 values and select unrelated experts.  Use the
        # dedicated BF16 x BF16 -> FP32 router projection instead.
        router_logits = torch.ops.mk_ascendc.matmul_f32_bf16(x, self.weight)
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
        topk_out, expert_idx_out, norm_out = torch.ops.mk_ascendc.moe_gating_topk(router_input, self.e_score_correction_bias, self.workspace)
        return topk_out, expert_idx_out, norm_out

class MoeFinalizeRouting(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip1 = None
        self.skip2 = None
        self.bias = None
        self.user_ws = None

    def forward(self, expanded_x, expanded_row_idx, expert_idx, scales, skip1=None):
        if skip1 is None:
            skip1_shape = (scales.shape[0], expanded_x.shape[1])
            if (
                self.skip1 is None
                or tuple(self.skip1.shape) != skip1_shape
                or self.skip1.dtype != expanded_x.dtype
                or self.skip1.device != expanded_x.device
            ):
                self.skip1 = torch.zeros(
                    skip1_shape, dtype=expanded_x.dtype, device=expanded_x.device
                )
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
