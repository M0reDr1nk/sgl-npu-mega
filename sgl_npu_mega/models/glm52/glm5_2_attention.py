from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch_npu
import torch.nn.functional as F
import torch.distributed as dist

from blade.graph.capture import current_capture

from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5
from sgl_npu_mega.layers.communicator import AllReduce
from sgl_npu_mega.layers.linear import Linear
from sgl_npu_mega.layers.quant_linear import mxfp8_projection
from sgl_npu_mega.operators import load_custom_operators

ops = torch.ops.mk_ascendc

# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29
MX_BLOCK_SIZE = 32


class MxFp8Linear(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            trans_b: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale = nn.Parameter(torch.empty(out_dim, in_dim // MX_BLOCK_SIZE, dtype=torch.uint8),
                                         requires_grad=False)
        self.trans_b = trans_b
        self.register_buffer("_native_weight_scale", None, persistent=False)

    def preprocess_weights(self):
        """Prepare logical [K,N] NZ weights and group-major scales after loading."""
        if self.trans_b or self._native_weight_scale is not None:
            return
        w = self.weight
        if w.ndim == 2:
            # ModelSlim can hand off a transposed view of an existing NZ [K,N].
            # Restore it before format_cast, which reuses already packed storage.
            logical = w.t()
            if not logical.is_contiguous():
                logical = torch_npu._npu_format_cast(w, 2).t().contiguous()
        elif w.shape == (self.out_dim // 32, self.in_dim // 16, 16, 32):
            if w.device.type == 'npu' and torch_npu.get_npu_format(w) == _NZ_FORMAT:
                logical = w.view(self.in_dim, self.out_dim)
            else:
                # Older callers supply physically packed NZ bytes in an ND tensor.
                logical = w.permute(1, 2, 0, 3).reshape(self.in_dim, self.out_dim)
        else:
            raise ValueError(f"Unexpected MXFP8 projection weight shape {tuple(w.shape)}")

        # This is the overload used by npu_format_cast on A5. It also has a
        # Meta kernel, so FX can trace preparation from a fresh checkpoint.
        # Keep the logical Torch weight. Each child binds the SDK layout to this storage.
        # 保留 Torch 的逻辑权重，各子函数用自己的布局描述绑定同一存储。
        nz = logical if torch_npu.get_npu_format(logical) == _NZ_FORMAT else torch_npu._npu_format_cast(logical, _NZ_FORMAT)
        self.weight = nn.Parameter(nz, requires_grad=False)
        pairs = self.weight_scale.reshape(self.out_dim, -1, 2)
        self._native_weight_scale = pairs.transpose(0, 1).contiguous()

    def forward(self, x: torch.Tensor, x_scale: torch.Tensor, *,
                prefer_bf16: bool = False) -> torch.Tensor:
        if self.trans_b:
            scale = self.weight_scale.reshape(self.out_dim, -1, 2).transpose(0, 1)
            return mxfp8_projection(x, self.weight.t(), x_scale, scale, torch.bfloat16)
        if self._native_weight_scale is None:
            self.preprocess_weights()
        dtype = torch.bfloat16 if prefer_bf16 else torch.float32
        return mxfp8_projection(
            x, self.weight, x_scale, self._native_weight_scale, dtype,
        )


class RMSNormDynamicMxFp8(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype), requires_grad=False)

    def forward(
            self, x: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.weight.dtype == torch.float32:
            self.weight = nn.Parameter(self.weight.to(torch.bfloat16), requires_grad=False)
        y, scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
            x, self.weight, epsilon=eps, dst_type=torch.float8_e4m3fn,
        )
        # Keep the model scale ABI; the SDK stores the same E8M0 bytes as uint8.
        # 保留模型的 scale 接口；SDK 的 uint8 存储仍是同一份 E8M0 字节。
        return y, scale.view(torch.float8_e8m0fnu).reshape(*x.shape[:-1], -1)


class RMSNormRopeScatter(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype), requires_grad=False)

    def forward(
            self,
            x: torch.Tensor,
            sin_cache: torch.Tensor,
            cos_cache: torch.Tensor,
            k_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
            eps: float
    ):
        if self.weight.dtype == torch.float32:
            self.weight = nn.Parameter(self.weight.to(torch.bfloat16), requires_grad=False)
        return ops.rms_norm_rope_scatter(
            x, self.weight, sin_cache, cos_cache, k_cache, slot_mapping, eps
        )


class LayerNorm(nn.Module):
    def __init__(
            self,
            normalized_shape: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)

    def forward(
            self, x: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        return torch.native_layer_norm(x, self.weight.shape, self.weight, self.bias, epsilon)[0]


class DSAIndexer(nn.Module):
    """Dynamic Sparse Attention indexer (quant_lightning_indexer)。

    作为 ``Glm52Attention`` 的成员, 在 ``forward`` 中被调用以产出
    ``topk_indices``。

    Full indexer 层跑完整流程; shared 层 (``is_skip_topK=True``) 直接
    复用 ``prev_topk_indices``。

    Args:
        model_args: Model configuration.
        layer_id: int.
        prefix: Full HF key path (e.g. ``model.layers.0.self_attn.indexer``).
    """

    def __init__(
            self,
            model_args: ModelArgsGLM5,
            layer_id: int,
            prefix: str = "",
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_id = layer_id
        self.hidden_size = model_args.hidden_size
        self.q_lora_rank = model_args.q_lora_rank
        self.index_n_heads = model_args.index_n_heads
        self.index_head_dim = model_args.index_head_dim
        self.qk_rope_head_dim = model_args.qk_rope_head_dim
        self.index_topk = model_args.index_topk
        self.native_c8 = model_args.indexer_native_c8
        self.epsilon = model_args.rms_norm_eps

        # wq_b: q_lora_rank → index_n_heads * index_head_dim
        self.wq_b = MxFp8Linear(
            in_dim=self.q_lora_rank, #2048
            out_dim=self.index_n_heads * self.index_head_dim, # 32*128=4096
            trans_b=True,
        )
        # wk: hidden_size → index_head_dim
        self.wk = Linear(self.hidden_size, self.index_head_dim)
        # weights_proj: hidden_size → index_n_heads
        self.weights_proj = Linear(self.hidden_size, self.index_n_heads)

        # k_norm: layernorm over index_head_dim
        self.k_norm = LayerNorm(normalized_shape=self.index_head_dim, dtype=torch.float32)
        # Triton indexer RoPE is opt-in. The default uses the CANN RoPE and
        # asymmetric quantization operators.
        self.use_triton_indexer_rope = os.getenv("MK_TRITON_SUPPORT_ENABLE", "0") == "1"
        if self.use_triton_indexer_rope:
            from sgl_npu_mega.operators import triton  # noqa: F401
        self.fuse_rope_quant = os.getenv("MK_GLM52_FUSED_ROPE_QUANT", "1") == "1"
        self._alignment_tensors: dict[str, torch.Tensor] = {}

    def _quantize_indexer(self, rotated, heads):
        quant, scale, _ = torch_npu.npu_dynamic_quant_asymmetric(
            rotated.reshape(-1, self.index_head_dim), dst_type=torch.float8_e4m3fn,
        )
        tokens = rotated.shape[0]
        return (
            quant.reshape(tokens, heads, self.index_head_dim),
            scale.reshape(tokens, heads),
        )

    @staticmethod
    def _indexer_coefficients(table, positions):
        capture = current_capture()
        if capture is None:
            selected = table.index_select(0, positions)
            return tuple(half.repeat_interleave(2, dim=-1) for half in selected.chunk(2, dim=-1))

        shared = capture.shared_inputs
        # All layers share the expanded table. Each position buffer selects its own rows.
        # 各层共用展开后的系数表，按各自的位置缓冲选择对应行。
        if table not in shared:
            shared[table] = tuple(half.repeat_interleave(2, dim=-1) for half in table.chunk(2, dim=-1))
        inputs = (table, positions)
        if inputs not in shared:
            shared[inputs] = tuple(F.embedding(positions, half) for half in shared[table])
        return shared[inputs]

    def _rope_quant(self, x, cache, positions):
        triton_ops = torch.ops.mk_triton
        if self.native_c8:
            return triton_ops.rope_dynamic_quant(
                x, cache, positions, self.qk_rope_head_dim, False, True,
            )
        if self.fuse_rope_quant:
            return triton_ops.rope_dynamic_quant(
                x, cache, positions, self.qk_rope_head_dim, False,
            )
        rotated = triton_ops.rope_siso(
            x, cache, positions, self.qk_rope_head_dim, False,
        )
        quant, scale, _ = torch_npu.npu_dynamic_quant_asymmetric(
            rotated.reshape(-1, self.index_head_dim), dst_type=torch.float8_e4m3fn,
        )
        return quant.reshape(x.shape), scale.reshape(x.shape[:-1])

    def forward(
            self,
            forward_batch_info: ForwardBatchInfo,
            hidden_state: torch.Tensor,
            q_lora_output: torch.Tensor,
            q_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Returns ``topk_indices`` ``[BS, 1, index_topk]`` dtype int32。"""
        index_cos_sin_cache = forward_batch_info.index_cos_sin_cache
        index_rope_positions = forward_batch_info.index_rope_positions
        slot_mapping = forward_batch_info.slot_mapping
        index_k_buffer = forward_batch_info.index_k_buffer
        index_k_scale_buffer = forward_batch_info.index_k_scale_buffer

        short_indices = getattr(forward_batch_info, "short_context_indices", None)
        if short_indices is None:
            idx_q = self.wq_b(q_lora_output, q_scale)
        wk = self.wk(hidden_state) #14
        idx_k = self.k_norm(wk, self.epsilon)
        idx_k_shape = idx_k.shape
        if self.use_triton_indexer_rope:
            if short_indices is None:
                idx_q, idx_q_scale = self._rope_quant(
                    idx_q.reshape(-1, self.index_n_heads, self.index_head_dim),
                    index_cos_sin_cache,
                    index_rope_positions,
                )
            idx_k, idx_k_scale = self._rope_quant(
                idx_k.reshape(-1, 1, self.index_head_dim),
                index_cos_sin_cache,
                index_rope_positions,
            )
        else:
            rows = idx_k.shape[0]
            cos, sin = forward_batch_info.indexer_cos_cache, forward_batch_info.indexer_sin_cache
            if cos is None or sin is None:
                cos, sin = self._indexer_coefficients(index_cos_sin_cache, index_rope_positions)
            q = idx_q if short_indices is None else torch.zeros_like(idx_k)
            rotated_q, rotated_k = torch_npu.npu_apply_rotary_pos_emb(
                q.reshape(1, rows, -1, self.index_head_dim),
                idx_k.reshape(1, rows, 1, self.index_head_dim),
                cos.reshape(1, rows, 1, -1), sin.reshape(1, rows, 1, -1),
                layout="BSND", rotary_mode="interleave",
            )
            if short_indices is None:
                idx_q, idx_q_scale = self._quantize_indexer(rotated_q.reshape(rows, -1), self.index_n_heads)
            idx_k, idx_k_scale = self._quantize_indexer(rotated_k.reshape(rows, -1), 1)
        idx_k = idx_k.reshape(idx_k_shape)

        index_k_buffer = torch_npu.npu_scatter_nd_update_(
            index_k_buffer[self.layer_id].detach(), slot_mapping, idx_k,
        )
        index_k_scale_buffer = torch_npu.npu_scatter_nd_update_(
            index_k_scale_buffer[self.layer_id].detach(), slot_mapping, idx_k_scale.reshape(-1, 1),
        )

        if short_indices is not None:
            # Keep the indexer K and scale writes for later queries that need top-k.
            self._alignment_tensors = {
                "attention_indexer_q_seq_len": forward_batch_info.q_seq_len,
                "attention_indexer_kv_seq_len": forward_batch_info.kv_seq_len,
            }
            return short_indices

        weights = self.weights_proj(hidden_state) #21
        weights_for_alignment = weights

        # todo
        idx_q = idx_q.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads, self.index_head_dim)
        idx_q_scale = idx_q_scale.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads)
        weights = weights.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads)
        topk_indices = torch_npu.npu_quant_lightning_indexer(
            idx_q,
            index_k_buffer.reshape(-1, 128, 1, 128),
            weights,
            idx_q_scale,
            index_k_scale_buffer.reshape(-1, 128, 1),
            query_quant_mode=0, key_quant_mode=0,
            actual_seq_lengths_query=forward_batch_info.q_seq_len,
            actual_seq_lengths_key=forward_batch_info.kv_seq_len,
            block_table=forward_batch_info.block_tables,
            layout_query="BSND", layout_key="PA_BSND",
            sparse_count=self.index_topk, sparse_mode=3,
        )
        self._alignment_tensors = {
            "attention_indexer_weights": weights_for_alignment,
            "attention_indexer_q_seq_len": forward_batch_info.q_seq_len,
            "attention_indexer_kv_seq_len": forward_batch_info.kv_seq_len,
        }
        return topk_indices


class Glm52Attention(nn.Module):
    """Multi-head Latent Attention (MLA) with Dynamic Sparse Attention indexer.

    内含 ``DSAIndexer`` 成员 (``self.indexer``), 在 ``forward`` 中调用
    以产出 ``topk_indices``。

    Args:
        model_args: Model configuration.
        layer_id: int.
        prefix: Full HF key path (e.g. ``model.layers.0.self_attn``).

    Pipeline::
        dynamic_mx_quant → q_a_proj → q_a_norm → q_b_proj
        → matmul_rope (吸收 w_kc + RoPE) → sparse_query
        → kv_a_proj → rms_norm_rope_scatter (写 KV cache)
        → self.indexer(...) → topk_indices
        → kv_quant_sparse_flash_attention → w_vc (V 逆变换)
        → dynamic_mx_quant → o_proj → all_reduce
    """

    def __init__(
            self,
            model_args: ModelArgsGLM5,
            layer_id: int,
            prefix: str = "",
            tp_size: int | None = None,
            tp_rank: int | None = None,
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_id = layer_id
        self.hidden_size = model_args.hidden_size
        self.tp_size = dist.get_world_size() if tp_size is None else tp_size
        self.tp_rank = dist.get_rank() if tp_rank is None else tp_rank
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid TP size or rank for GLM Attention")
        if self.tp_size > 1 and self.tp_size != dist.get_world_size():
            raise NotImplementedError("TP subgroups are not implemented")
        if model_args.num_attention_heads % self.tp_size:
            raise ValueError("attention head count must be TP divisible")
        self.world_size = self.tp_size
        self.num_heads = model_args.num_attention_heads // self.tp_size
        self.q_lora_rank = model_args.q_lora_rank
        self.kv_lora_rank = model_args.kv_lora_rank
        self.qk_head_dim = model_args.qk_head_dim
        self.qk_nope_head_dim = model_args.qk_nope_head_dim
        self.qk_rope_head_dim = model_args.qk_rope_head_dim
        self.v_head_dim = model_args.v_head_dim
        self.kv_a_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.index_topk_freq = model_args.index_topk_freq
        self.index_skip_topk_offset = model_args.index_skip_topk_offset
        self.variance_epsilon = model_args.rms_norm_eps
        # Match SGLang RadixAttention.  Although the absorbed MLA query has
        # kv_lora_rank + qk_rope_head_dim physical elements, its dot product
        # is algebraically the original qk_head_dim dot product.
        self.attention_scale = self.qk_head_dim ** -0.5

        # ── Q projection (low-rank absorbed) ──────────────────────────────
        # q_a_proj: hidden_size → q_lora_rank
        self.q_a_proj = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.q_lora_rank
        )
        self.q_a_layernorm = RMSNormDynamicMxFp8(hidden_size=self.q_lora_rank, dtype=torch.float32)
        # q_b_proj: q_lora_rank → num_heads * qk_head_dim
        self.q_b_proj = MxFp8Linear(
            in_dim=self.q_lora_rank, out_dim=self.num_heads * self.qk_head_dim
        )

        # ── KV projection (fused latent + MQA k_rope) ─────────────────────
        # kv_a_proj_with_mqa: hidden_size → kv_lora_rank + qk_rope_head_dim
        self.kv_a_proj_with_mqa = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.kv_a_dim
        )
        self.kv_a_layernorm = RMSNormRopeScatter(hidden_size=self.kv_lora_rank, dtype=torch.float32)
        # kv_b_proj: loaded as a whole via state_dict, then split
        #    into w_kc + w_vc in post_load (apply_nz=False because the
        #    split / transpose must happen before NZ conversion).
        # kv_b_proj: kv_lora_rank → num_heads * (qk_nope_head_dim + v_head_dim)
        self.kv_b_proj = Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim))

        # w_kc / w_vc are *derived* tensors (not in state_dict).
        # Set as plain attributes in post_load.
        self.w_kc: torch.Tensor | None = None
        self.w_vc: torch.Tensor | None = None

        # ── Output projection ─────────────────────────────────────────────
        # o_proj: num_heads * v_head_dim → hidden_size
        self.o_proj = MxFp8Linear(
            in_dim=self.num_heads * self.v_head_dim,
            out_dim=self.hidden_size, #6144
            trans_b=True,
        )

        # ── DSA indexer ──
        if self.dsa_layer_skips_topk(self.layer_id, model_args.num_hidden_layers):
            self.indexer = None
        else:
            self.indexer = DSAIndexer(
                model_args, layer_id, prefix=f"{prefix}.indexer",
            )

        if self.tp_size > 1:
            self.all_reduce = AllReduce(self.tp_size)
        self._alignment_tensors: dict[str, torch.Tensor] = {}
        # Storage pointers the host model still owns; see preprocess_weights.
        self._host_owned_storages: frozenset = frozenset()

    def preprocess_weights(self, host_owned_storages=None):
        """Prepare attention weights once, before DAG capture.

        Convert row-major MXFP8 projections to their runtime layout, then
        split ``kv_b_proj.weight`` into ``w_kc`` (Q absorption) and ``w_vc``
        (V inverse transform).  The original KV-B parameter is not used by
        this model's forward after the split, so release its storage instead
        of retaining a full duplicate for every decoder layer.

        ``host_owned_storages`` lists the storages handed over zero-copy by
        the host model.  Those are never released here: the host keeps
        serving eager prefill (``layer.kv_b_proj(kv_a)``) and its own NPU
        graphs from the same addresses, and freeing them hands live weight
        memory back to the allocator.  The set is remembered so the lazy
        call in ``prepare_attn`` keeps the same guarantee.
        """

        if host_owned_storages is None:
            host_owned_storages = self._host_owned_storages
        else:
            self._host_owned_storages = frozenset(host_owned_storages)

        for norm in (self.q_a_layernorm, self.kv_a_layernorm):
            if norm.weight.dtype != torch.bfloat16:
                norm.weight = nn.Parameter(norm.weight.to(torch.bfloat16), requires_grad=False)

        for projection in (
            self.q_a_proj,
            self.q_b_proj,
            self.kv_a_proj_with_mqa,
        ):
            projection.preprocess_weights()

        kv_b_weight = self.kv_b_proj.weight.data
        if kv_b_weight.numel() == 0:
            return

        w_kc, w_vc = kv_b_weight.unflatten(
            0, (-1, self.qk_nope_head_dim + self.v_head_dim)
        ).split([self.qk_nope_head_dim, self.v_head_dim], dim=1)

        self.w_kc = w_kc.contiguous()
        self.w_vc = w_vc.transpose(1, 2).contiguous()
        source = kv_b_weight.untyped_storage()
        kept = {
            self.w_kc.untyped_storage().data_ptr(),
            self.w_vc.untyped_storage().data_ptr(),
        }
        kept.update(host_owned_storages)
        self.kv_b_proj.weight = nn.Parameter(
            torch.empty(
                0,
                dtype=kv_b_weight.dtype,
                device=kv_b_weight.device,
            ),
            requires_grad=False,
        )
        if source.data_ptr() not in kept and source.nbytes():
            source.resize_(0)

    def dsa_layer_skips_topk(self, layer_id: int, num_hidden_layers : int) -> bool:
        if layer_id >= num_hidden_layers:
            return (layer_id - num_hidden_layers) != 0
        return (
                max(layer_id - self.index_skip_topk_offset + 1, 0)
                % self.index_topk_freq
                != 0
        )

    def prepare_attn(
            self,
            forward_batch_info: ForwardBatchInfo,
            hidden_state: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Q/KV 投影 + Q 吸收 + RoPE + 写 KV cache。

        Returns: ``(q_out, kvkr_cache, kv_a_out, q_a_normed_out,
        q_a_normed_scale, q_a_proj_out, q_b_proj_out, q_input_quantized,
        q_input_scale)``.
            q_a_normed_scale          : fp8(e8m0) activation scale (indexer 用)
            q_a_normed_out : fp8(e4m3) Q latent (indexer 用)
            q_out          : bf16 [BS, Hl, Dkv] (稀疏注意力用)
        """
        load_custom_operators()
        if self.w_kc is None or self.w_vc is None:
            self.preprocess_weights()
        x, x_scale = torch_npu.npu_dynamic_mx_quant(hidden_state, dst_type=torch_npu.float8_e4m3fn)

        q_a_proj_out = self.q_a_proj(x, x_scale, prefer_bf16=True)

        q_a_normed_out, q_a_normed_scale = self.q_a_layernorm(
            q_a_proj_out, self.variance_epsilon
        )

        q_b_proj_out = self.q_b_proj(q_a_normed_out, q_a_normed_scale)

        q_out = ops.matmul_rope(
            q_b_proj_out, self.w_kc, forward_batch_info.mla_sin_cache, forward_batch_info.mla_cos_cache
        )
        # todo
        q_out = q_out.reshape(forward_batch_info.q_seq_len.shape[0],
                              q_out.shape[0] // forward_batch_info.q_seq_len.shape[0], q_out.shape[1], q_out.shape[2])

        kv_a_out = self.kv_a_proj_with_mqa(x, x_scale) #11

        kvkr_cache = self.kv_a_layernorm(#12
            kv_a_out,
            forward_batch_info.mla_sin_cache,
            forward_batch_info.mla_cos_cache,
            forward_batch_info.k_cache[self.layer_id],
            forward_batch_info.slot_mapping,
            self.variance_epsilon
        )

        return (
            q_out,
            kvkr_cache,
            kv_a_out,
            q_a_normed_out,
            q_a_normed_scale,
            q_a_proj_out,
            q_b_proj_out,
            x,
            x_scale,
        )

    @staticmethod
    def _split_projection(projected, first_width):
        # Materialize the two projections for child kernels with dense inputs.
        # 原生子函数需要连续输入，在图内为两个投影切片生成连续张量。
        capture = current_capture()
        if capture is None:
            return projected.split((first_width, projected.shape[-1] - first_width), dim=-1)
        key = (projected.device, projected.shape[-1], first_width)
        if key not in capture.shared_inputs:
            capture.shared_inputs[key] = (
                torch.arange(first_width, dtype=torch.int32, device=projected.device),
                torch.arange(first_width, projected.shape[-1], dtype=torch.int32, device=projected.device),
            )
        return tuple(projected.index_select(2, columns) for columns in capture.shared_inputs[key])

    def _prepare_interleaved_mla(self, hidden, info):
        rows = hidden.shape[0]
        fp8 = torch.float8_e4m3fn
        hidden_quant, hidden_scale = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=fp8)
        q_a = self.q_a_proj(hidden_quant, hidden_scale, prefer_bf16=True)
        q_lora, _ = torch_npu.npu_rms_norm(
            q_a, self.q_a_layernorm.weight, epsilon=self.variance_epsilon,
        )
        q_quant, q_scale = torch_npu.npu_dynamic_mx_quant(q_lora, dst_type=fp8)
        q_b = self.q_b_proj(q_quant, q_scale, prefer_bf16=True)
        kv = torch_npu.npu_dtype_cast(self.kv_a_proj_with_mqa(hidden_quant, hidden_scale), torch.bfloat16)
        q_nope, q_pe = self._split_projection(q_b.view(rows, self.num_heads, -1), self.qk_nope_head_dim)
        k_nope, k_pe = self._split_projection(kv.view(rows, 1, -1), self.kv_lora_rank)
        k_nope, _ = torch_npu.npu_rms_norm(
            k_nope.reshape(rows, self.kv_lora_rank), self.kv_a_layernorm.weight,
            epsilon=self.variance_epsilon,
        )
        q_absorbed = torch_npu.npu_transpose_batchmatmul(
            q_nope.contiguous(), self.w_kc, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
        )
        q_pe, k_pe = torch_npu.npu_apply_rotary_pos_emb(
            q_pe.contiguous().unsqueeze(0), k_pe.contiguous().unsqueeze(0),
            info.mla_cos_cache.view(1, rows, 1, -1), info.mla_sin_cache.view(1, rows, 1, -1),
            layout="BSND", rotary_mode="interleave",
        )
        info.kv_pool.set_kv_buffer(self, info.slot_mapping, k_nope, k_pe)
        cache, _ = info.kv_pool.get_kv_buffer(self.layer_id)
        query = torch.cat((q_absorbed.view(-1, self.kv_lora_rank),
                           q_pe.view(-1, self.qk_rope_head_dim)), dim=1).view(rows, self.num_heads, -1)
        alignment = {
            "attention_q_input_quantized": hidden_quant,
            "attention_q_input_scale": hidden_scale,
            "attention_q_a_projection": q_a,
            "attention_q_a_norm_quantized": q_quant,
            "attention_q_a_norm_scale": q_scale,
            "attention_q_b_output": q_b.view(rows, self.num_heads, -1),
            "attention_kv_a_projection": kv,
            "attention_q_nope_absorbed": q_absorbed,
            "attention_q_rope_output": q_pe.squeeze(0),
            "attention_q_absorbed": query,
        }
        # Multiple requests use BSND lengths; a single request keeps its TND plan.
        # 多请求使用 BSND 的逐请求长度，单请求保留已验证的 TND 编排。
        requests = info.q_seq_len.shape[0]
        q_out = query if requests == 1 else query.view(requests, -1, self.num_heads, query.shape[-1])
        return q_out, cache, q_quant, q_scale, alignment

    def _prepare_packed_mla(self, hidden, info, *, query_norm):
        if self.w_kc is None or self.w_vc is None:
            self.preprocess_weights()
        qa, qb, kv = self.q_a_proj, self.q_b_proj, self.kv_a_proj_with_mqa
        fp8, scale_type = torch.float8_e4m3fn, torch.float8_e8m0fnu
        quant, scale = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=fp8)
        cache = info.k_cache[self.layer_id]
        empty_rope = torch.empty((1, 1, 1, 0), dtype=torch.bfloat16, device=hidden.device)
        q, q_rope, _, q_norm, q_norm_scale = torch_npu.npu_mla_prolog_v3(
            quant, qa.weight, qb.weight, self.w_kc, kv.weight,
            self.q_a_layernorm.weight, self.kv_a_layernorm.weight,
            info.mla_sin_cache, info.mla_cos_cache, cache, empty_rope,
            cache_index=info.slot_mapping.reshape(-1),
            dequant_scale_x=scale.reshape(hidden.shape[0], -1).view(scale_type),
            dequant_scale_w_dq=qa.weight_scale.view(scale_type),
            dequant_scale_w_uq_qr=qb.weight_scale.view(scale_type),
            dequant_scale_w_dkv_kr=kv.weight_scale.view(scale_type),
            rmsnorm_epsilon_cq=self.variance_epsilon,
            rmsnorm_epsilon_ckv=self.variance_epsilon,
            cache_mode="PA_BSND", query_norm_flag=query_norm, weight_quant_mode=3,
            kv_cache_quant_mode=3, ckvkr_repo_mode=1, quant_scale_repo_mode=1, tile_size=128,
        )
        query = torch.cat((q.reshape(-1, self.kv_lora_rank),
                           q_rope.reshape(-1, self.qk_rope_head_dim)), dim=1)
        q_out = query.reshape(info.q_seq_len.shape[0], -1, self.num_heads, query.shape[-1])
        alignment = {
            "attention_q_input_quantized": quant,
            "attention_q_input_scale": scale,
            "attention_q_nope_absorbed": q,
            "attention_q_rope_output": q_rope,
            "attention_q_absorbed": query.reshape(hidden.shape[0], self.num_heads, -1),
        }
        if query_norm:
            alignment.update(attention_q_a_norm_quantized=q_norm, attention_q_a_norm_scale=q_norm_scale)
        return q_out, cache, q_norm, q_norm_scale, alignment

    def forward(
            self,
            forward_batch_info: ForwardBatchInfo,
            hidden_state: torch.Tensor,
            prev_topk_indices: torch.Tensor | None = None,
            force_reuse_topk: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reuse_topk = force_reuse_topk or self.indexer is None
        if forward_batch_info.packed_rope_split_half:
            query_norm = not reuse_topk and forward_batch_info.short_context_indices is None
            q_out, kvkr_cache, q_a_normed_out, q_a_normed_scale, alignment_tensors = self._prepare_packed_mla(
                hidden_state, forward_batch_info, query_norm=query_norm,
            )
        elif forward_batch_info.kv_pool is not None:
            q_out, kvkr_cache, q_a_normed_out, q_a_normed_scale, alignment_tensors = self._prepare_interleaved_mla(
                hidden_state, forward_batch_info,
            )
        else:
            (
                q_out,
                kvkr_cache,
                kv_a_out,
                q_a_normed_out,
                q_a_normed_scale,
                q_a_proj_out,
                q_b_proj_out,
                q_input_quantized,
                q_input_scale,
            ) = self.prepare_attn(forward_batch_info, hidden_state)
            q_out_flat = q_out.reshape(-1, q_out.shape[-2], q_out.shape[-1])
            alignment_tensors = {
                "attention_q_input_quantized": q_input_quantized,
                "attention_q_input_scale": q_input_scale,
                "attention_q_a_projection": q_a_proj_out,
                "attention_kv_a_projection": kv_a_out,
                # Q-A normalization returns FP8 data and one E8M0 scale per
                # 32 values. The comparison script dequantizes this pair
                # before comparing it with Native's BF16 q_lora tensor.
                "attention_q_a_norm_quantized": q_a_normed_out,
                "attention_q_a_norm_scale": q_a_normed_scale,
                "attention_q_b_output": q_b_proj_out.reshape(
                    -1, self.num_heads, self.qk_head_dim
                ),
                "attention_q_nope_absorbed": q_out_flat[..., : self.kv_lora_rank],
                "attention_q_rope_output": q_out_flat[..., self.kv_lora_rank :],
                "attention_q_absorbed": q_out_flat,
            }

        topk_indices = prev_topk_indices if reuse_topk else self.indexer(
            forward_batch_info, hidden_state, q_a_normed_out, q_a_normed_scale,
        )
        if forward_batch_info.short_context_indices is not None:
            topk_indices = forward_batch_info.short_context_indices
        alignment_tensors["attention_topk_indices"] = topk_indices.reshape(-1, topk_indices.shape[-1])
        if self.indexer is not None and not reuse_topk:
            alignment_tensors.update(self.indexer._alignment_tensors)

        layout_query = "TND" if q_out.ndim == 3 else "BSND"
        if layout_query == "TND":
            topk_indices = topk_indices.reshape(-1, *topk_indices.shape[-2:])
        attn_output = torch_npu.npu_kv_quant_sparse_flash_attention(
            q_out, kvkr_cache, kvkr_cache, topk_indices, self.qk_head_dim ** -0.5, 2, 2,
            block_table=forward_batch_info.block_tables,
            actual_seq_lengths_query=forward_batch_info.q_seq_len,
            actual_seq_lengths_kv=forward_batch_info.kv_seq_len,
            layout_query=layout_query, layout_kv="PA_BSND", sparse_mode=3,
            attention_mode=2, rope_head_dim=self.qk_rope_head_dim,
        )

        attn_output = attn_output.reshape(-1, *attn_output.shape[-2:])
        alignment_tensors["attention_latent_output"] = attn_output

        attn_mm_output = torch_npu.npu_transpose_batchmatmul(
            attn_output, self.w_vc, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
        )
        alignment_tensors["attention_value_output"] = attn_mm_output

        # todo
        attn_mm_output = attn_mm_output.reshape(attn_mm_output.shape[0], -1)

        attn_mm_fp8_out, attn_mm_fp8_scale = torch_npu.npu_dynamic_mx_quant(
            attn_mm_output, dst_type=torch_npu.float8_e4m3fn,
        )
        # todo
        attn_mm_fp8_scale = attn_mm_fp8_scale.reshape(attn_mm_fp8_scale.shape[0], -1)

        o_proj_local_output = self.o_proj(
            attn_mm_fp8_out, attn_mm_fp8_scale
        )
        alignment_tensors["attention_o_proj_local_output"] = (
            o_proj_local_output
        )

        if self.tp_size > 1:
            o_output = self.all_reduce(o_proj_local_output)
        else:
            o_output = o_proj_local_output

        alignment_tensors["attention_allreduce_output"] = o_output
        alignment_tensors["attention_output"] = o_output
        self._alignment_tensors = alignment_tensors

        return o_output, topk_indices
