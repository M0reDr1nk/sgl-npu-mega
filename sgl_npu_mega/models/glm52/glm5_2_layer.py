"""GLM5.2 decoder layer — attention (MLA), dense MLP, MoE.

Each module accepts a ``prefix`` parameter (matching the HF checkpoint key path
without ``model.``) and implements ``load_weights(hf_dict)`` for self-contained
weight loading.

Reference: vLLM ``DeepseekV2Attention`` / ``DeepseekV2MoE``
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/deepseek_v2.py
"""

import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch_npu

from blade.graph.capture.registry import _get_capture_context
from torch import Tensor

from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from sgl_npu_mega.models.glm52.parallel import ExpertPartition
from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention
from sgl_npu_mega.layers.layernorm import RMSNorm
from sgl_npu_mega.layers.linear import Linear
from sgl_npu_mega.operators import load_custom_operators
from sgl_npu_mega.layers.quant_linear import W4A8GroupedLinear, MXFP8Linear
from sgl_npu_mega.layers.moe import *
from sgl_npu_mega.layers.communicator import AllReduce
from sgl_npu_mega.layers.activation import SwigluGroupQuant
from blade.graph.capture.registry import _set_layer_id, _reset_layer_id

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
            # Both paths partition gate/up identically before the TP reduction.
            # 两条路径均先划分 gate/up 通道，down 投影后再做 TP 归约。
            self.gate_up_proj = Linear(hidden_size, 2 * gate_n)
            self.down_proj = Linear(gate_n, hidden_size)

        if tp_size > 1:
            self.all_reduce = AllReduce(tp_size)
        self._alignment_tensors: dict[str, Tensor] = {}

    # ── Forward ───────────────────────────────────────────────────────────

    @staticmethod
    def _use_override(name: str, computed: Tensor, override: Tensor | None) -> Tensor:
        if override is None:
            return computed
        if (
            override.shape != computed.shape
            or override.dtype != computed.dtype
            or override.device != computed.device
        ):
            raise ValueError(
                f"{name} override metadata mismatch: computed="
                f"(shape={tuple(computed.shape)}, dtype={computed.dtype}, "
                f"device={computed.device}), override="
                f"(shape={tuple(override.shape)}, dtype={override.dtype}, "
                f"device={override.device})"
            )
        return override

    def forward(
        self,
        x: Tensor,
        gate_up_override: Tensor | None = None,
        swiglu_override: Tensor | None = None,
    ) -> Tensor:
        mlp_input = x
        if self.quantized:
            return self._forward_quant(x, gate_up_override, swiglu_override)
        computed_gate_up = self.gate_up_proj(x)
        gate_up_input = self._use_override(
            "gate_up_output", computed_gate_up, gate_up_override
        )
        computed_swiglu = torch_npu.npu_swiglu(gate_up_input, dim=-1)
        down_input = self._use_override(
            "swiglu_output", computed_swiglu, swiglu_override
        )
        out = self.down_proj(down_input)
        local_out = out
        if self.tp_size > 1:
            out = self.all_reduce(out)
        self._alignment_tensors = {
            "input_denseMlpOp": mlp_input,
            "input_gateUpProjOp": mlp_input,
            "output_gateUpProjOp": computed_gate_up,
            "input_siluAndMulOp": gate_up_input,
            "output_siluAndMulOp": computed_swiglu,
            "input_downProjOp": down_input,
            "output_downProjLocalOp": local_out,
            "output_downProjOp": out,
            "dense_gate_up_output": computed_gate_up,
            "dense_swiglu_output": computed_swiglu,
            "dense_down_output": out,
        }
        return out

    def _forward_quant(
        self,
        x: Tensor,
        gate_up_override: Tensor | None = None,
        swiglu_override: Tensor | None = None,
    ) -> Tensor:
        """W4A8 quantized forward with optional TP allreduce."""
        mlp_input = x
        x_fp8, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)

        # Column parallel: each device produces [M, intermediate_size/tp]
        computed_up = self.gate_up_proj(x_fp8, x_scale)
        swiglu_input = self._use_override(
            "gate_up_output", computed_up, gate_up_override
        )

        # SwiGLU halves: [M, ffn_size/tp]
        computed_swiglu = torch_npu.npu_swiglu(swiglu_input)
        down_input = self._use_override(
            "swiglu_output", computed_swiglu, swiglu_override
        )

        h_fp8, h_scale = torch_npu.npu_dynamic_mx_quant(down_input, dst_type=torch_npu.float8_e4m3fn)
        # Row parallel: partial [M, hidden_size], then allreduce
        out = self.down_proj(h_fp8, h_scale)
        local_out = out
        if self.tp_size > 1:
            out = self.all_reduce(out)
        self._alignment_tensors = {
            "input_denseMlpOp": mlp_input,
            "input_gateUpProjOp": mlp_input,
            "output_gateUpProjOp": computed_up,
            "input_siluAndMulOp": swiglu_input,
            "output_siluAndMulOp": computed_swiglu,
            "input_downProjOp": down_input,
            "dense_down_quantized_input": h_fp8,
            "dense_down_input_scale": h_scale,
            "output_downProjLocalOp": local_out,
            "output_downProjOp": out,
            "dense_gate_up_output": computed_up,
            "dense_swiglu_output": computed_swiglu,
            "dense_down_output": out,
        }
        return out


class Glm52MoESharedExpert(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        n_shared_experts = model_args.n_shared_experts
        assert(n_shared_experts == 1)
        self.prefix = prefix
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size
        self.gate_up_proj = MXFP8Linear(up_in_features, up_out_features, is_gate_up=True)
        self.down_proj = MXFP8Linear(down_in_features, down_out_features)
        self._alignment_tensors: dict[str, Tensor] = {}

    def forward(
        self,
        hidden_states: Tensor,
        gate_up_override: Tensor | None = None,
        swiglu_override: Tensor | None = None,
    ) -> Tensor:
        shared_input = hidden_states
        quantized, x_scale = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch_npu.float8_e4m3fn)
        computed_gate_up = self.gate_up_proj(quantized, x_scale)
        gate_up_input = Glm52DenseMLP._use_override(
            "shared_expert_gate_up_output", computed_gate_up, gate_up_override
        )
        capture = _get_capture_context()
        computed_swiglu = None
        if (capture is not None and capture._release_intermediate_storage and swiglu_override is None
                and gate_up_input.ndim == 2 and 0 < gate_up_input.shape[0] <= 32
                and gate_up_input.shape[1] in (512, 1024, 2048, 3072, 4096)):
            down_input, swiglu_scale = torch_npu.npu_swiglu_mx_quant(
                gate_up_input, activate_left=True, dst_type=torch.float8_e4m3fn,
            )
        else:
            computed_swiglu = torch_npu.npu_swiglu(gate_up_input)
            logical_down_input = Glm52DenseMLP._use_override(
                "shared_expert_swiglu_output", computed_swiglu, swiglu_override
            )
            down_input, swiglu_scale = torch_npu.npu_dynamic_mx_quant(
                logical_down_input, dst_type=torch_npu.float8_e4m3fn,
            )
        output = self.down_proj(down_input, swiglu_scale)
        self._alignment_tensors = {
            "input_sharedExpertsOp": shared_input,
            "input_sharedExpertsGateUpProjOp": shared_input,
            "output_sharedExpertsGateUpProjOp": computed_gate_up,
            "input_sharedExpertsSiluAndMulOp": gate_up_input,
            "output_sharedExpertsDownProjOp": output,
        }
        if computed_swiglu is not None:
            self._alignment_tensors.update({
                "output_sharedExpertsSiluAndMulOp": computed_swiglu,
                "input_sharedExpertsDownProjOp": logical_down_input,
            })
        return output

class Glm52MoEExpert(nn.Module):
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
        if ep_size > 1 and tp_size > 1:
            raise NotImplementedError("EP expert forward currently requires TP1")
        self.ep_comm = MoeEPCommunication(ep_size, ep_rank) if ep_size > 1 else None
        num_experts = self.expert_partition.local_count
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size

        # Routing metadata belongs to the model, independently of its implementation.
        # 路由元数据由模型持有，不依赖手写算子对象。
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
        if self.ep_comm is not None:
            self.init_routing = MoeInitRouting(self.num_experts)
            self.activ = SwigluGroupQuant(-1, model_args.num_experts_per_tok)
            self.finalize_routing = MoeFinalizeRouting()

        if self.ep_comm is not None and not self.routed_mxfp8:
            self.up_proj = W4A8GroupedLinear(
                num_experts, up_in_features, up_out_features, block_in, block_out, True,
            )
            self.down_proj = W4A8GroupedLinear(
                num_experts, down_in_features, down_out_features, block_in, block_out, False,
            )
        self.routed_scale = float(model_args.routed_scaling_factor)
        self._alignment_tensors: dict[str, Tensor] = {}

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
            quantization = dict(scale=weight_scale, scale_dtype=torch_npu.float8_e8m0fnu)
        else:
            weight = weight.view(experts, columns, k // 2)
            quantization = dict(antiquant_scale=weight_scale, x_dtype=torch.float8_e4m3fn,
                                weight_dtype=torch_npu.float4_e2m1fn_x2)
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[weight.transpose(1, 2)], per_token_scale=[scale],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=groups, split_item=2, group_list_type=1, group_type=0,
            output_dtype=torch.bfloat16, **quantization,
        )[0]

    def _forward_native(self, hidden_states, topk_weights, expert_ids, shared_output):
        expanded, row_map, groups, scale = torch_npu.npu_moe_init_routing_v2(
            hidden_states, expert_ids, active_num=expert_ids.numel(), expert_num=self.num_experts,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, self.num_experts], quant_mode=3,
        )
        scale = scale.reshape(expanded.shape[0], -1, 2)
        # Match SGLang's fused MXFP expert projection and its FP32 epilogue.
        # 与 SGLang 一样使用原生 MXFP 专家投影融合，保留 FP32 epilogue 的数值语义。
        experts, columns = self.w13_weight_scale.shape[:2]
        k = expanded.shape[1]
        weight = self.w13_weight if self.routed_mxfp8 else self.w13_weight.view(experts, columns, k // 2)
        weight_scale = self.w13_weight_scale.view(experts, columns, k // 64, 2).transpose(1, 2)
        quantized, quant_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=expanded, weight=[weight.transpose(1, 2)], weight_scale=[weight_scale],
            x_scale=scale, group_list=groups, dequant_mode=2, dequant_dtype=torch.float32,
            quant_mode=2, quant_dtype=torch.float8_e4m3fn, group_list_type=1,
            weight_dtype=None if self.routed_mxfp8 else torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch_npu.float8_e8m0fnu, x_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        down = self._native_grouped_matmul(quantized, quant_scale, groups, self.w2_weight, self.w2_weight_scale)
        # Mode 2 consumes the token-major inverse map from the SDK routing call.
        # 模式 2 读取 SDK InitRouting 的 token-major 逆映射。
        routed = torch_npu.npu_moe_finalize_routing(down, None, None, None, topk_weights, row_map, expert_ids,
                                                 drop_pad_mode=2)
        routed = routed * self.routed_scale
        output = routed if shared_output is None else routed + shared_output
        self._alignment_tensors = {
            "routed_expanded_input": expanded,
            "routed_expanded_input_scale": scale,
            "routed_expanded_row_idx": row_map,
            "routed_expert_counts": groups,
            "routed_swiglu_quantized": quantized,
            "routed_swiglu_scale": quant_scale,
            "routed_down_output": down,
            "routed_finalize_output": output,
        }
        return output

    def forward(self, hidden_states: Tensor, topk_out: Tensor, expert_idx_out: Tensor,
                skip1: Tensor | None = None) -> Tensor:
        if self.ep_comm is None:
            return self._forward_native(hidden_states, topk_out, expert_idx_out, skip1)

        load_custom_operators()
        expandedXOut, expandedRowIdxOut, expertCumsum, expanded_scale, activeExperts = self.init_routing(hidden_states, expert_idx_out)
        expandedRowIdxOut = torch.abs(expandedRowIdxOut)
        global_cumsum = expertCumsum
        routedInput, expanded_scale, expertCumsum, activeExperts, matrix = self.ep_comm(
            expandedXOut, expanded_scale, global_cumsum
        )
        if self.routed_mxfp8:
            from sgl_npu_mega.operators.python.grouped_matmul_mxfp8 import grouped_matmul_mxfp8

            gateUpOut = grouped_matmul_mxfp8(
                routedInput, self.w13_weight, expertCumsum, expanded_scale, self.w13_weight_scale, activeExperts,
            )
            ready_expert = expertCumsum
        else:
            gateUpOut, ready_expert = self.up_proj(
                routedInput, expertCumsum, expanded_scale, expertCumsum,
                self.w13_weight, self.w13_weight_scale, activeExperts,
            )
        swigluQuant, swigluScale, swigluOrigin, ready_expert_swiglu = self.activ(
            gateUpOut, expertCumsum, ready_expert,
        )
        if self.routed_mxfp8:
            downOut = grouped_matmul_mxfp8(
                swigluQuant, self.w2_weight, expertCumsum, swigluScale, self.w2_weight_scale, activeExperts,
            )
        else:
            downOut, _ = self.down_proj(
                swigluQuant, expertCumsum, swigluScale, ready_expert_swiglu,
                self.w2_weight, self.w2_weight_scale, activeExperts,
            )
        returned = self.ep_comm.combine(downOut, matrix)
        x_out = self.finalize_routing(returned, expandedRowIdxOut, expert_idx_out, topk_out, skip1=skip1)
        self._alignment_tensors = {
            "routed_expanded_input": routedInput,
            "routed_expanded_input_scale": expanded_scale,
            "routed_expanded_row_idx": expandedRowIdxOut,
            "routed_expert_counts": expertCumsum,
            "routed_active_experts": activeExperts,
            "routed_expert_cumsum": expertCumsum,
            "routed_gate_up_output": gateUpOut,
            "routed_swiglu_quantized": swigluQuant,
            "routed_swiglu_scale": swigluScale,
            "routed_swiglu_output": swigluOrigin,
            "routed_down_output": downOut,
            "routed_finalize_output": x_out,
        }
        if matrix is not None:
            self._alignment_tensors.update({
                "routed_global_expert_cumsum": global_cumsum,
                "routed_ep_cumsum_matrix": matrix,
                "routed_dispatch_input": expandedXOut,
                "routed_combine_output": returned,
            })
        return x_out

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
        self.gate = MoeGating("", model_args.num_experts_per_tok, torch.bfloat16, model_args.hidden_size, num_experts, with_bias = True)
        self._alignment_tensors: dict[str, Tensor] = {}

    @staticmethod
    def _layer_override(forward_batch_info, name: str, layer_idx: int):
        values = getattr(forward_batch_info, name, None) if forward_batch_info else None
        return values.get(layer_idx) if values else None

    @staticmethod
    def _use_override(name: str, computed: Tensor, override: Tensor | None) -> Tensor:
        return Glm52DenseMLP._use_override(name, computed, override)

    def forward(self, hidden_states: Tensor, forward_batch_info=None) -> Tensor:
        router_override = self._layer_override(
            forward_batch_info, "moe_router_logits_overrides", self.layer_idx
        )
        topk_out, expert_idx_out = self.gate(
            hidden_states, router_logits_override=router_override
        )

        routed_ids = self._use_override(
            "moe_topk_ids",
            expert_idx_out,
            self._layer_override(
                forward_batch_info, "moe_topk_ids_overrides", self.layer_idx
            ),
        )
        routed_weights = self._use_override(
            "moe_topk_weights",
            topk_out,
            self._layer_override(
                forward_batch_info, "moe_topk_weights_overrides", self.layer_idx
            ),
        )

        computed_shared = self.shared_experts(
            hidden_states,
            gate_up_override=self._layer_override(
                forward_batch_info,
                "moe_shared_gate_up_output_overrides",
                self.layer_idx,
            ),
            swiglu_override=self._layer_override(
                forward_batch_info,
                "moe_shared_swiglu_output_overrides",
                self.layer_idx,
            ),
        )
        shared_for_add = self._use_override(
            "moe_shared_output",
            computed_shared,
            self._layer_override(
                forward_batch_info, "moe_shared_output_overrides", self.layer_idx
            ),
        )

        routed_override = self._layer_override(
            forward_batch_info, "moe_routed_output_overrides", self.layer_idx
        )
        # Finalize already supports adding skip1. Feed the shared-expert branch
        # there on the normal path; routed-stage overrides still need the
        # standalone add because they represent the pre-shared result.
        fuse_shared = routed_override is None
        computed_routed = self.experts(
            hidden_states, routed_weights, routed_ids,
            skip1=shared_for_add if fuse_shared else None,
        )
        routed_for_add = self._use_override(
            "moe_routed_output", computed_routed, routed_override
        )

        if fuse_shared:
            added = routed_for_add
        else:
            added = torch.add(routed_for_add, shared_for_add)
        reduced = self.all_reduce(added)
        self._alignment_tensors = {
            "input_moeOp": hidden_states,
            "input_gateOp": hidden_states,
            "output_gateOp": self.gate._alignment_router_logits,
            "moe_router_logits": self.gate._alignment_router_logits,
            "moe_correction_bias": self.gate.e_score_correction_bias,
            "output_gateMatmulOp": self.gate._alignment_router_logits,
            # Save raw pairs.  The comparison script canonicalizes IDs and
            # weights together on CPU; torch.sort on capture placeholders
            # would otherwise create values outside the Mega graph.
            "moe_topk_ids": expert_idx_out,
            "moe_topk_weights": topk_out,
            "input_routedExpertsOp": hidden_states,
            "output_routedExpertsOp": computed_routed,
            "output_scaledRoutedExpertsOp": computed_routed,
            **self.experts._alignment_tensors,
            **self.shared_experts._alignment_tensors,
            "output_sharedExpertsOp": computed_shared,
            "input_routedAddOp": routed_for_add,
            "input_sharedAddOp": shared_for_add,
            "output_addOp": added,
            "input_moeAllReduceOp": added,
            "output_moeAllReduceOp": reduced,
            "output_moeOp": reduced,
        }
        return reduced


# ============================================================================
#  Decoder Layer
# ============================================================================

class Glm52DecoderLayer(nn.Module):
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
        # References captured at Native-equivalent mathematical boundaries.
        # They point at graph buffers and are materialized after graph.run().
        self._semantic_dump_tensors: dict[str, Tensor] = {}

    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, prev_topk_indices=None, force_reuse_topk: bool | None=None,):
        # Tag all ops captured inside this layer with a ``layer{N}`` stage label
        # so their output tensors can be dumped per-layer after ``graph.run()``.
        _layer_token = _set_layer_id(f"layer{self.layer_idx}")
        try:
            semantic = {}
            decoder_inputs = getattr(
                forward_batch_info, "decoder_input_overrides", None
            )
            decoder_input_override = (
                decoder_inputs.get(self.layer_idx) if decoder_inputs else None
            )
            if decoder_input_override is not None:
                semantic["computed_input_decoderLayerOp"] = hidden_state
                hidden_state = Glm52DenseMLP._use_override(
                    "decoder_input", hidden_state, decoder_input_override
                )

                residual_inputs = getattr(
                    forward_batch_info, "decoder_residual_overrides", None
                )
                residual_override = (
                    residual_inputs.get(self.layer_idx) if residual_inputs else None
                )
                if residual is None or residual_override is None:
                    raise ValueError(
                        "decoder input override requires both computed and "
                        f"override residuals for layer {self.layer_idx}"
                    )
                semantic["computed_residual_input_decoderLayerOp"] = residual
                residual = Glm52DenseMLP._use_override(
                    "decoder_residual", residual, residual_override
                )

            semantic.update({
                "input_decoderLayerOp": hidden_state,
                "input_inputLayernormOp": hidden_state,
            })
            if residual is not None:
                semantic["residual_input_decoderLayerOp"] = residual
            # ① input_layernorm: 对输入做 RMSNorm + residual 融合
            #    第一层 residual=None 用单独 RMSNorm; 后续层用融合 AddRmsNorm
            input_norm_is_fused = residual is not None
            hidden_state, residual = self.input_layernorm(hidden_state, residual)
            semantic["output_inputLayernormOp"] = hidden_state
            semantic["residual_after_inputLayernormOp"] = residual
            if input_norm_is_fused:
                semantic["inputLayernormRstdOp"] = (
                    self.input_layernorm._last_add_rms_norm_rstd
                )
                semantic["inputLayernormWeightOp"] = self.input_layernorm.weight
            semantic["input_selfAttnOp"] = hidden_state

            hidden_state, topk_indices = self.self_attn(
                forward_batch_info,
                hidden_state,
                prev_topk_indices=prev_topk_indices,
                force_reuse_topk= force_reuse_topk,
            )
            computed_attention_output = hidden_state
            semantic.update(self.self_attn._alignment_tensors)
            if topk_indices is not None:
                semantic["output_selfAttnTopkIndicesOp"] = topk_indices

            # Validation-only boundary injection.  Keep the real attention in
            # the graph (including cache/indexer side effects), but allow a
            # trusted Native tensor to drive the remainder of a selected
            # layer while attention accuracy is investigated independently.
            overrides = getattr(
                forward_batch_info, "attention_output_overrides", None
            )
            override = overrides.get(self.layer_idx) if overrides else None
            if override is not None:
                if override.shape != computed_attention_output.shape:
                    raise ValueError(
                        "attention output override shape mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{tuple(computed_attention_output.shape)}, got "
                        f"{tuple(override.shape)}"
                    )
                if override.dtype != computed_attention_output.dtype:
                    raise ValueError(
                        "attention output override dtype mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{computed_attention_output.dtype}, got "
                        f"{override.dtype}"
                    )
                if override.device != computed_attention_output.device:
                    raise ValueError(
                        "attention output override device mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{computed_attention_output.device}, got "
                        f"{override.device}"
                    )
                semantic["computed_output_selfAttnOp"] = computed_attention_output
                hidden_state = override
                semantic["attention_output_override"] = override
            semantic["output_selfAttnOp"] = hidden_state

            # ③ post_attention_layernorm: 对注意力输出做 RMSNorm + residual 融合
            semantic["input_postAttnLayernormOp"] = hidden_state
            hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)
            semantic["output_postAttnLayernormOp"] = hidden_state
            semantic["residual_after_postAttnLayernormOp"] = residual

            # ④ mlp: 前馈网络 (Dense MLP 或 MoE)
            mlp_overrides = getattr(forward_batch_info, "mlp_input_overrides", None)
            mlp_override = (
                mlp_overrides.get(self.layer_idx) if mlp_overrides else None
            )
            if mlp_override is not None:
                if (
                    mlp_override.shape != hidden_state.shape
                    or mlp_override.dtype != hidden_state.dtype
                    or mlp_override.device != hidden_state.device
                ):
                    raise ValueError(
                        "MLP input override metadata mismatch for layer "
                        f"{self.layer_idx}: computed="
                        f"(shape={tuple(hidden_state.shape)}, "
                        f"dtype={hidden_state.dtype}, device={hidden_state.device}), "
                        f"override=(shape={tuple(mlp_override.shape)}, "
                        f"dtype={mlp_override.dtype}, device={mlp_override.device})"
                    )
                semantic["computed_input_mlpOp"] = hidden_state
                hidden_state = mlp_override
                semantic["mlp_input_override"] = mlp_override
            semantic["input_mlpOp"] = hidden_state
            if isinstance(self.mlp, Glm52DenseMLP):
                gate_up_overrides = getattr(
                    forward_batch_info, "gate_up_output_overrides", None
                )
                swiglu_overrides = getattr(
                    forward_batch_info, "swiglu_output_overrides", None
                )
                hidden_state = self.mlp(
                    hidden_state,
                    gate_up_override=(
                        gate_up_overrides.get(self.layer_idx)
                        if gate_up_overrides
                        else None
                    ),
                    swiglu_override=(
                        swiglu_overrides.get(self.layer_idx)
                        if swiglu_overrides
                        else None
                    ),
                )
            else:
                hidden_state = self.mlp(hidden_state, forward_batch_info)
            semantic["output_mlpOp"] = hidden_state
            semantic.update(getattr(self.mlp, "_alignment_tensors", {}))

            # SGLang runs layer_communicator.postprocess_layer here.  Mega's
            # Dense MLP already owns the required TP reduction, so this is an
            # identity boundary, but exposing the same semantic names makes
            # the end of layer 0 directly comparable without using layer 1
            # as an indirect proxy.
            semantic["input_postprocessLayerOp"] = hidden_state
            semantic["output_postprocessLayerOp"] = hidden_state
            semantic["residual_output_postprocessLayerOp"] = residual
            self._semantic_dump_tensors = semantic

            return hidden_state, residual, topk_indices
        finally:
            _reset_layer_id(_layer_token)
