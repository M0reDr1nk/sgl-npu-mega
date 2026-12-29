"""GLM-5.3/5.2 decoder layer — attention (MLA), dense MLP, MoE.

Each module accepts a ``prefix`` parameter (matching the HF checkpoint key path
without ``model.``) and implements ``load_weights(hf_dict)`` for self-contained
weight loading.
"""

import torch
from torch import nn
from torch import Tensor
import torch_npu

from bladert.graph.capture import current_capture
from bladert.graph.capture import layer_scope

from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from sgl_npu_mega.parallel import ExpertPartition
from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention
from sgl_npu_mega.layers.layernorm import (
    RMSNorm,
    rms_norm_dynamic_mx_quant_rows_supported,
)
from sgl_npu_mega.layers.linear import Linear
from sgl_npu_mega.layers.quant_linear import MXFP8Linear
from sgl_npu_mega.layers.moe import MoeGating
from sgl_npu_mega.layers.communicator import AllReduce
from sgl_npu_mega.operators.ascendc.moe_init_routing import (
    SHARE_ROWS_MAX_ROUTES,
    try_direct_route,
)

# SwigluMxQuant's contract covers the BS8 (48-row) and BS16+MTP5 (96-row)
# verify captures; the GLM-5.2 projection contracts cover up to 128 rows.
_SWIGLU_MX_QUANT_MAX_ROWS = 128

# ============================================================================

# ============================================================================
#  Dense MLP  (SwiGLU)

class Glm52DenseMLP(nn.Module):
    """Standard SwiGLU dense feed-forward, with optional W4A8 quantization.

    ``out = down(silu(gate(x)) * up(x))``

    Quantized checkpoints use fused gate/up MXFP8 weights and public CANN
    quantization, projection and SwiGLU calls.

    Supports tensor parallelism (TP):
    - gate/up: column parallel → split N dimension (no communication)
    - down:   row parallel    → split K dimension → allreduce

    Args:
        hidden_size: Input/output dimension.
        intermediate_size: Intermediate (ffn) dimension.
        prefix: Full HF key path (e.g. ``model.layers.0.mlp.shared_experts``).
        quantized: If True, use W4A8 quantized path (Ascend 950).
        tp_size: Tensor parallelism degree. 1 = no TP.
    """

    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            prefix: str = "",
            quantized: bool = False,
            tp_size: int = 1,
            tp_rank: int = 0,
    ):
        super().__init__()
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.quantized = quantized
        self.tp_size = tp_size
        self.tp_rank = tp_rank

        if intermediate_size % tp_size:
            raise ValueError("Dense FFN intermediate size must be TP divisible")
        gate_n = intermediate_size // tp_size
        if quantized:
            self.gate_up_proj = MXFP8Linear(hidden_size, gate_n, is_gate_up=True)
            self.down_proj = MXFP8Linear(gate_n, hidden_size)
        else:
            # Both paths partition gate/up identically; the TP reduction runs
            # after the down projection.
            self.gate_up_proj = Linear(hidden_size, 2 * gate_n)
            self.down_proj = Linear(gate_n, hidden_size)

        if tp_size > 1:
            self.all_reduce = AllReduce(tp_size)

    def forward(
        self,
        x: Tensor | None,
        *,
        x_quant: Tensor | None = None,
        x_scale: Tensor | None = None,
    ) -> Tensor:
        """Run the dense SwiGLU MLP."""
        if self.quantized:
            return self._forward_quant(x, x_quant=x_quant, x_scale=x_scale)
        gate_up = self.gate_up_proj(x)
        swiglu = torch_npu.npu_swiglu(gate_up, dim=-1)
        out = self.down_proj(swiglu)
        if self.tp_size > 1:
            out = self.all_reduce(out)
        return out

    def _forward_quant(
        self,
        x: Tensor | None,
        *,
        x_quant: Tensor | None = None,
        x_scale: Tensor | None = None,
    ) -> Tensor:
        """W4A8 quantized forward with optional TP allreduce."""
        if x_quant is None or x_scale is None:
            x_fp8, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
        else:
            x_fp8 = x_quant

        # Column parallel: each device produces [M, intermediate_size/tp]
        gate_up = self.gate_up_proj(x_fp8, x_scale)

        # SwiGLU halves: [M, ffn_size/tp]. Fuse SwiGLU + MX quant when the
        # capture releases intermediate storage, mirroring the shared expert.
        # SwigluMxQuant's tile contract requires dimNTail == 256, i.e. the
        # gate_up width (2 * column) is a multiple of 512; otherwise fall back.
        capture = current_capture()
        if (
            capture is not None
            and capture._release_intermediate_storage
            and gate_up.ndim == 2
            and 0 < gate_up.shape[0] <= _SWIGLU_MX_QUANT_MAX_ROWS
            and gate_up.shape[1] % 512 == 0
        ):
            h_fp8, h_scale = torch_npu.npu_swiglu_mx_quant(
                gate_up, activate_left=True, dst_type=torch.float8_e4m3fn,
            )
        else:
            swiglu = torch_npu.npu_swiglu(gate_up)
            h_fp8, h_scale = torch_npu.npu_dynamic_mx_quant(
                swiglu, dst_type=torch_npu.float8_e4m3fn
            )
        # Row parallel: partial [M, hidden_size], then allreduce
        out = self.down_proj(h_fp8, h_scale)
        if self.tp_size > 1:
            out = self.all_reduce(out)
        return out


class Glm52MoESharedExpert(nn.Module):
    """Single shared-expert MLP executed alongside the routed experts."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        n_shared_experts = model_args.n_shared_experts
        assert n_shared_experts == 1
        self.prefix = prefix
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size
        self.gate_up_proj = MXFP8Linear(up_in_features, up_out_features, is_gate_up=True)
        self.down_proj = MXFP8Linear(down_in_features, down_out_features)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        pre_quant: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Run the quantized shared-expert SwiGLU MLP."""
        if pre_quant is not None:
            quantized, x_scale = pre_quant
        else:
            quantized, x_scale = torch_npu.npu_dynamic_mx_quant(
                hidden_states, dst_type=torch_npu.float8_e4m3fn
            )
        gate_up = self.gate_up_proj(quantized, x_scale)
        capture = current_capture()
        if (
            capture is not None
            and capture._release_intermediate_storage
            and gate_up.ndim == 2
            and 0 < gate_up.shape[0] <= _SWIGLU_MX_QUANT_MAX_ROWS
            and gate_up.shape[1] % 512 == 0
        ):
            down_input, swiglu_scale = torch_npu.npu_swiglu_mx_quant(
                gate_up, activate_left=True, dst_type=torch.float8_e4m3fn,
            )
        else:
            swiglu = torch_npu.npu_swiglu(gate_up)
            down_input, swiglu_scale = torch_npu.npu_dynamic_mx_quant(
                swiglu, dst_type=torch_npu.float8_e4m3fn,
            )
        return self.down_proj(down_input, swiglu_scale)

class Glm52MoEExpert(nn.Module):
    """Routed-expert MLP holding local expert weights and running native grouped matmuls."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        prefix: str = "",
        quantized: bool = False,
        ep_size: int = 1,
        ep_rank: int = 0,
    ):
        super().__init__()
        self.prefix = prefix

        self.expert_partition = ExpertPartition(
            model_args.n_routed_experts, ep_size, ep_rank
        )
        if ep_size > 1:
            raise NotImplementedError("EP > 1 is not supported in pure-native GLM MoE")
        num_experts = self.expert_partition.local_count
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size

        # Routing metadata belongs to the model, independently of its implementation.
        self.num_experts = model_args.n_routed_experts
        self.routed_mxfp8 = model_args.routed_expert_quantization == "w8a8_mxfp8"
        block_in = 32
        block_out = 16
        self.w13_weight, self.w13_weight_scale = self._expert_weights(
            num_experts, 2 * up_out_features, up_in_features, block_in, block_out,
        )
        self.w2_weight, self.w2_weight_scale = self._expert_weights(
            num_experts, down_out_features, down_in_features, block_in, block_out,
        )
        self.routed_scale = float(model_args.routed_scaling_factor)

    def _expert_weights(self, experts, n, k, block_k, block_n):
        groups = k // block_k
        if self.routed_mxfp8:
            weight_shape = (experts, n, k)
            scale_shape = (experts, n, groups)
            weight_dtype, scale_dtype = torch.float8_e4m3fn, torch.float8_e8m0fnu
        else:
            weight_shape = (experts, groups // 2, n // block_n, block_n, block_k)
            scale_shape = (experts, n, groups // 2, 2)
            weight_dtype = scale_dtype = torch.uint8
        return (
            nn.Parameter(torch.empty(weight_shape, dtype=weight_dtype), requires_grad=False),
            nn.Parameter(torch.empty(scale_shape, dtype=scale_dtype), requires_grad=False),
        )

    def _native_grouped_matmul(self, x, scale, groups, weight, weight_scale):
        experts, columns = weight_scale.shape[:2]
        k = x.shape[1]
        weight_scale = [weight_scale.view(experts, columns, k // 64, 2).transpose(1, 2)]
        if self.routed_mxfp8:
            quantization = {"scale": weight_scale, "scale_dtype": torch_npu.float8_e8m0fnu}
        else:
            weight = weight.view(experts, columns, k // 2)
            quantization = {"antiquant_scale": weight_scale, "x_dtype": torch.float8_e4m3fn,
                            "weight_dtype": torch_npu.float4_e2m1fn_x2}
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[weight.transpose(1, 2)], per_token_scale=[scale],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=groups, split_item=2, group_list_type=1, group_type=0,
            output_dtype=torch.bfloat16, **quantization,
        )[0]

    def _forward_native(
        self, hidden_states, topk_weights, expert_ids, shared_output, *, routing=None
    ):
        if routing is None:
            routing = torch_npu.npu_moe_init_routing_v2(
                hidden_states, expert_ids, active_num=expert_ids.numel(),
                expert_num=self.num_experts,
                expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[0, self.num_experts], quant_mode=3,
            )
        expanded, row_map, groups, scale = routing
        scale = scale.reshape(expanded.shape[0], -1, 2)
        # Match SGLang's fused MXFP expert projection and its FP32 epilogue.
        experts, columns = self.w13_weight_scale.shape[:2]
        k = expanded.shape[1]
        weight = (
            self.w13_weight
            if self.routed_mxfp8
            else self.w13_weight.view(experts, columns, k // 2)
        )
        weight_scale = self.w13_weight_scale.view(experts, columns, k // 64, 2).transpose(1, 2)
        quantized, quant_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=expanded, weight=[weight.transpose(1, 2)], weight_scale=[weight_scale],
            x_scale=scale, group_list=groups, dequant_mode=2, dequant_dtype=torch.float32,
            quant_mode=2, quant_dtype=torch.float8_e4m3fn, group_list_type=1,
            weight_dtype=None if self.routed_mxfp8 else torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch_npu.float8_e8m0fnu, x_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        down = self._native_grouped_matmul(
            quantized, quant_scale, groups, self.w2_weight, self.w2_weight_scale
        )
        # Mode 2 consumes the token-major inverse map from the SDK routing call.
        # Routed scaling is folded into MoeGatingTopK, and shared_output is added
        # directly via skip1 to eliminate tail Muls + Add on the critical path.
        return torch_npu.npu_moe_finalize_routing(
            down, shared_output, None, None, topk_weights, row_map, expert_ids,
            drop_pad_mode=2,
        )

    def forward(
        self,
        hidden_states: Tensor,
        topk_out: Tensor,
        expert_idx_out: Tensor,
        skip1: Tensor | None = None,
        *,
        routing: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply routed expert matmuls using the top-k weights and expert ids."""
        return self._forward_native(
            hidden_states, topk_out, expert_idx_out, skip1, routing=routing
        )

# ============================================================================
#  MoE  (Mixture of Experts)
# ============================================================================

class Glm52MoE(nn.Module):
    """GLM5.2 Mixture-of-Experts, with optional W4A8 quantization.

    * Router: ``x → gate → top-k softmax``
    * Per-expert gate/up/down via ``grouped_matmul``
    * Shared experts (dense MLP, added after routed output)

    Routed experts use packed FP4 for W4A8 or shared ND FP8 for W8A8.
    Both formats use E8M0 per-block scales.

    Args:
        model_args: Model configuration.
        prefix: Full HF key path (e.g. ``model.layers.3.mlp``).
        quantized: If True, use W4A8 quantized path (Ascend 950).
    """

    def __init__(
            self,
            model_args: ModelArgsGLM5,
            tp_size: int = 1,
            prefix: str = "",
            quantized: bool = False,
            layer_idx: int = -1,
            ep_size: int = 1,
            ep_rank: int = 0,
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_idx = layer_idx
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.tp_size = tp_size
        self.experts = Glm52MoEExpert(
            model_args, tp_size, ep_size=ep_size, ep_rank=ep_rank
        )
        self.shared_experts = Glm52MoESharedExpert(model_args, tp_size)
        self.all_reduce = AllReduce(tp_size)
        num_experts = model_args.n_routed_experts
        self.gate = MoeGating(
            "",
            model_args.num_experts_per_tok,
            torch.bfloat16,
            model_args.hidden_size,
            num_experts,
            with_bias=True,
            routed_scaling_factor=model_args.routed_scaling_factor,
        )

    def forward(self, hidden_states: Tensor, forward_batch_info=None) -> Tensor:
        """Run router, routed experts and shared expert, returning the MoE output."""
        topk_out, expert_idx_out = self.gate(
            hidden_states,
            expert_pool_votes=getattr(forward_batch_info, "expert_pool_votes", None),
        )

        routing = None
        shared_pre_quant = None
        capture = current_capture()
        if capture is not None:
            pre_q: list = []
            routing = try_direct_route(
                hidden_states,
                expert_idx_out,
                self.experts.num_experts,
                capture,
                share_rows=True,
                max_routes=SHARE_ROWS_MAX_ROUTES,
                pre_quant_out=pre_q,
            )
            if routing is not None and pre_q:
                shared_pre_quant = pre_q[0]

        shared_output = self.shared_experts(hidden_states, pre_quant=shared_pre_quant)
        # Finalize adds shared_output directly via skip1 to eliminate a tail Add.
        added = self.experts(
            hidden_states, topk_out, expert_idx_out,
            skip1=shared_output,
            routing=routing,
        )
        return self.all_reduce(added)


# ============================================================================
#  Decoder Layer
# ============================================================================

class Glm52DecoderLayer(nn.Module):
    """One GLM-5.2 decoder layer: attention, dense/shared/routed MLP and residual."""

    def __init__(
            self,
            model_args: ModelArgsGLM5,
            is_moe_layer: bool,
            layer_id: int,
            prefix: str = "",
            tp_size: int = 1,
            tp_rank: int = 0,
            ep_size: int = 1,
            ep_rank: int = 0,
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_idx = layer_id
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        # Layer norms
        self.input_layernorm = RMSNorm(
            model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16,
        )
        self.post_attention_layernorm = RMSNorm(
            model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16,
        )
        self.self_attn = Glm52Attention(
            model_args, layer_id, prefix=f"{prefix}.self_attn",
            tp_size=tp_size, tp_rank=tp_rank,
        )
        # Self-attention
        if is_moe_layer:
            self.mlp = Glm52MoE(
                model_args, tp_size, prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
                layer_idx=layer_id,
                ep_size=ep_size, ep_rank=ep_rank,
            )
        else:
            self.mlp = Glm52DenseMLP(
                hidden_size=model_args.hidden_size,
                intermediate_size=model_args.intermediate_size,
                prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        positions,
        hidden_state,
        residual,
        prev_topk_indices=None,
        force_reuse_topk: bool | None = None,
    ):
        """Run one decoder layer and return hidden state, residual and top-k indices."""
        del positions
        with layer_scope(f"layer{self.layer_idx}"):
            # ① input_layernorm: fuse RMSNorm with the residual addition (and
            #    MXFP8 quantization when attention skips the BF16 indexer).
            capture = current_capture()
            release_intermediates = (
                capture is not None
                and getattr(capture, "_release_intermediate_storage", False)
            )
            reuse_topk = bool(force_reuse_topk) or self.self_attn.indexer is None
            mla_layout = (
                forward_batch_info.packed_rope_split_half
                or forward_batch_info.kv_pool is not None
            )
            fuse_input_norm_quant = (
                release_intermediates
                and reuse_topk
                and not self.input_layernorm.with_bias
                and mla_layout
            )
            fused_with_residual = fuse_input_norm_quant and residual is not None
            # The standalone fused RMSNorm op needs a row count that splits
            # evenly across the device's vector cores; unsupported rows fall back.
            fused_standalone = (
                fuse_input_norm_quant
                and residual is None
                and hidden_state.ndim == 2
                and rms_norm_dynamic_mx_quant_rows_supported(
                    hidden_state.shape[0], hidden_state.device
                )
            )
            if fused_with_residual or fused_standalone:
                if fused_with_residual:
                    attn_quant, residual, attn_scale, _ = (
                        torch_npu.npu_add_rms_norm_dynamic_mx_quant(
                            hidden_state,
                            residual,
                            self.input_layernorm.weight,
                            epsilon=self.input_layernorm.variance_epsilon,
                            dst_type=torch.float8_e4m3fn,
                        )
                    )
                else:
                    attn_quant, attn_scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
                        hidden_state,
                        self.input_layernorm.weight,
                        epsilon=self.input_layernorm.variance_epsilon,
                        dst_type=torch.float8_e4m3fn,
                    )
                    residual = hidden_state
                attn_scale = attn_scale.view(torch.float8_e8m0fnu)
                hidden_state, topk_indices = self.self_attn(
                    forward_batch_info,
                    None,
                    prev_topk_indices=prev_topk_indices,
                    force_reuse_topk=force_reuse_topk,
                    hidden_quant=attn_quant,
                    hidden_scale=attn_scale,
                )
            else:
                hidden_state, residual = self.input_layernorm(hidden_state, residual)
                # ② self_attn: run MLA attention and produce top-k indices.
                hidden_state, topk_indices = self.self_attn(
                    forward_batch_info,
                    hidden_state,
                    prev_topk_indices=prev_topk_indices,
                    force_reuse_topk=force_reuse_topk,
                )

            # ③ post_attention_layernorm: fuse RMSNorm with the residual addition on
            # the attention output (and MXFP8 quantization for quantized Dense MLP).
            fuse_post_norm_quant = (
                release_intermediates
                and residual is not None
                and isinstance(self.mlp, Glm52DenseMLP)
                and self.mlp.quantized
                and not self.post_attention_layernorm.with_bias
            )
            if fuse_post_norm_quant:
                mlp_quant, residual, mlp_scale, _ = torch_npu.npu_add_rms_norm_dynamic_mx_quant(
                    hidden_state,
                    residual,
                    self.post_attention_layernorm.weight,
                    epsilon=self.post_attention_layernorm.variance_epsilon,
                    dst_type=torch.float8_e4m3fn,
                )
                mlp_scale = mlp_scale.view(torch.float8_e8m0fnu)
                hidden_state = self.mlp(None, x_quant=mlp_quant, x_scale=mlp_scale)
            else:
                hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)
                # ④ mlp: feed-forward network (dense MLP or MoE).
                if isinstance(self.mlp, Glm52DenseMLP):
                    hidden_state = self.mlp(hidden_state)
                else:
                    hidden_state = self.mlp(hidden_state, forward_batch_info)

            return hidden_state, residual, topk_indices
