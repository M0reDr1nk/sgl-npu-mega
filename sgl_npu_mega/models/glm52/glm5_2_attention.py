from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch_npu
import torch.nn.functional as F
import torch.distributed as dist

from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5
from sgl_npu_mega.layers.communicator import AllReduce
from sgl_npu_mega.layers.linear import Linear

ops = torch.ops.mk_ascendc

# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29
MX_BLOCK_SIZE = 32


def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align


class MxFp8Linear(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            trans_b: bool = False,
            total_tiles: int = -1
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale = nn.Parameter(torch.empty(out_dim, in_dim // MX_BLOCK_SIZE, dtype=torch.uint8),
                                         requires_grad=False)
        self.trans_b = trans_b
        self.total_tiles = total_tiles

    def preprocess_weights(self):
        block_size = (32, 16)
        r = round_up(self.weight.shape[0], block_size[0])
        c = round_up(self.weight.shape[1], block_size[1])
        r_pad = r - self.weight.shape[0]
        c_pad = c - self.weight.shape[1]

        # SGLang/vLLM hand off ModelSlim-processed weights in FRACTAL_NZ
        # storage while retaining the logical 2-D shape.  The MegaKernel
        # matmul wrapper describes that same storage as [N/32, K/16, 16, 32].
        # Reshape it directly instead of materializing NZ -> ND -> NZ copies.
        # External frameworks retain ownership of the original Parameter, so
        # such copies cannot be reclaimed by replacing ``self.weight`` and can
        # otherwise accumulate for every decoder layer.
        if (
            self.weight.device.type == "npu"
            and torch_npu.get_npu_format(self.weight) == _NZ_FORMAT
            and r_pad == 0
            and c_pad == 0
        ):
            self.weight = nn.Parameter(
                self.weight.reshape(
                    r // block_size[0],
                    c // block_size[1],
                    block_size[1],
                    block_size[0],
                ),
                requires_grad=False,
            )
            return

        weight_nd = self.weight
        if self.weight.device.type == "npu":
            # ACL_FORMAT_ND
            weight_nd = torch_npu.npu_format_cast(self.weight, 2)

        
        # second_last_left, second_last_right): columns use c_pad, rows r_pad.
        nd_mat = F.pad(weight_nd, (0, c_pad, 0, r_pad))

        nz_mat = torch.permute(
            torch.reshape(
                nd_mat,
                (r // block_size[0], block_size[0], c // block_size[1], block_size[1]),
            ),
            [0, 2, 3, 1],
        )
        self.weight = nn.Parameter(torch.ops.npu.npu_format_cast(nz_mat, _NZ_FORMAT), requires_grad=False)

    def forward(self, x: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if not self.trans_b:
            if self.weight.ndim == 2:
                self.preprocess_weights()
            elif self.weight.ndim != 4:
                raise RuntimeError(
                    "MxFp8Linear weight must be ND [N,K] or prepared NZ 4-D; "
                    f"got shape={tuple(self.weight.shape)}"
                )
            return ops.matmul_mxfp8(x, self.weight, x_scale, self.weight_scale, self.total_tiles)
        else:
            return ops.matmul_mxfp8_colmajor(x, self.weight, x_scale, self.weight_scale, self.total_tiles)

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
        return ops.rms_norm_dynamic_mxfp8(x, self.weight, eps)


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
        self.normalized_shape = torch.Tensor([normalized_shape]).to(torch.int64)
        self.weight = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)

    def forward(
            self, x: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        y, _, _ = ops.layer_norm_v4(
            x, self.normalized_shape, self.weight, self.bias, epsilon
        )
        return y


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
        # [TILE-PARITY] tc 32 -> TN=128/32t: match 6bcd0e6d tile count
        # (N128K2048; green in the Bug B era per the EXP-3 note).
        self.wq_b = MxFp8Linear(
            in_dim=self.q_lora_rank, #2048
            out_dim=self.index_n_heads * self.index_head_dim, # 32*128=4096
            trans_b=True,
            total_tiles=32
        )
        # wk: hidden_size → index_head_dim
        self.wk = Linear(self.hidden_size, self.index_head_dim, quantized=False, total_tiles=8)
        # weights_proj: hidden_size → index_n_heads
        self.weights_proj = Linear(self.hidden_size, self.index_n_heads, quantized=False, total_tiles=4)

        # k_norm: layernorm over index_head_dim
        self.k_norm = LayerNorm(normalized_shape=self.index_head_dim, dtype=torch.float32)
        # Triton indexer RoPE is opt-in. The default is AscendC indexer_rope
        # followed by dynamic_quant_v2, which is the path before c96a7eaee.
        self.use_triton_indexer_rope = os.getenv("MK_TRITON_SUPPORT_ENABLE", "0") == "1"
        self.fuse_rope_quant = os.getenv("MK_GLM52_FUSED_ROPE_QUANT", "1") == "1"
        self._alignment_tensors: dict[str, torch.Tensor] = {}

    def _quantize_indexer(self, rotated, heads):
        quant, scale, _ = ops.dynamic_quant_v2(
            rotated.reshape(-1, self.index_head_dim)
        )
        tokens = rotated.shape[0]
        return (
            quant.reshape(tokens, heads, self.index_head_dim),
            scale.reshape(tokens, heads),
        )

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
        quant, scale, _ = ops.dynamic_quant_v2(rotated.reshape(-1, self.index_head_dim))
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
            flat_k = idx_k.reshape(idx_k.shape[0], -1)
            if short_indices is None:
                rotated_q, rotated_k = ops.indexer_rope(
                    index_rope_positions,
                    idx_q.reshape(idx_q.shape[0], -1),
                    flat_k,
                    index_cos_sin_cache,
                )
                idx_q, idx_q_scale = self._quantize_indexer(
                    rotated_q, self.index_n_heads
                )
            else:
                _, rotated_k = ops.indexer_rope(
                    index_rope_positions, flat_k, flat_k, index_cos_sin_cache,
                )
            idx_k, idx_k_scale = self._quantize_indexer(rotated_k, 1)
        idx_k = idx_k.reshape(idx_k_shape)

        index_k_buffer = ops.scatter_update(index_k_buffer[self.layer_id], slot_mapping, idx_k)
        index_k_scale_buffer = ops.scatter_update(index_k_scale_buffer[self.layer_id], slot_mapping, idx_k_scale.reshape(-1, 1))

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
        topk_indices = ops.quant_lightning_indexer(
            idx_q,
            index_k_buffer.reshape(-1, 128, 1, 128),
            weights,
            idx_q_scale,
            index_k_scale_buffer.reshape(-1, 128, 1),
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            forward_batch_info.block_tables,
            self.index_topk,
            3,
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
            in_dim=self.hidden_size, out_dim=self.q_lora_rank, total_tiles = 16
        )
        self.q_a_layernorm = RMSNormDynamicMxFp8(hidden_size=self.q_lora_rank, dtype=torch.float32)
        # q_b_proj: q_lora_rank → num_heads * qk_head_dim
        self.q_b_proj = MxFp8Linear(
            in_dim=self.q_lora_rank, out_dim=self.num_heads * self.qk_head_dim, total_tiles = 16
        )

        # ── KV projection (fused latent + MQA k_rope) ─────────────────────
        # kv_a_proj_with_mqa: hidden_size → kv_lora_rank + qk_rope_head_dim
        self.kv_a_proj_with_mqa = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.kv_a_dim, total_tiles = 8
        )
        self.kv_a_layernorm = RMSNormRopeScatter(hidden_size=self.kv_lora_rank, dtype=torch.float32)
        # kv_b_proj: loaded as a whole via state_dict, then split
        #    into w_kc + w_vc in post_load (apply_nz=False because the
        #    split / transpose must happen before NZ conversion).
        # kv_b_proj: kv_lora_rank → num_heads * (qk_nope_head_dim + v_head_dim)
        self.kv_b_proj = Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                                quantized=False)

        # w_kc / w_vc are *derived* tensors (not in state_dict).
        # Set as plain attributes in post_load.
        self.w_kc: torch.Tensor | None = None
        self.w_vc: torch.Tensor | None = None

        # ── Output projection ─────────────────────────────────────────────
        # o_proj: num_heads * v_head_dim → hidden_size
        # [TILE-32] tc 24 -> TN=256/24t: d90770ce config; N256K2048 branch
        # is network-proven (wq_b runs it green). Supersedes the EXP-3
        # tc=96 workaround (TN=64/96t) forced by the Bug B {64,128} era:
        # TN=128/48t feeding fused_all_reduce loses precision.
        self.o_proj = MxFp8Linear(
            in_dim=self.num_heads * self.v_head_dim,
            out_dim=self.hidden_size, #6144
            trans_b=True,
            total_tiles=24
        ) # oproj 32tile对比24tile不会更快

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

        for projection in (
            self.q_a_proj,
            self.q_b_proj,
            self.kv_a_proj_with_mqa,
        ):
            if projection.weight.ndim == 2:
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
        if self.w_kc == None or self.w_vc == None:
            self.preprocess_weights()
        x, x_scale = ops.dynamic_mx_quant(hidden_state)

        # todo
        x_scale = x_scale.reshape(x_scale.shape[0], -1)

        q_a_proj_out = self.q_a_proj(x, x_scale) #7

        q_a_normed_out, q_a_normed_scale = self.q_a_layernorm(
            q_a_proj_out, self.variance_epsilon
        )

        q_b_proj_out = self.q_b_proj(q_a_normed_out, q_a_normed_scale) #9 降低tile数 与 #13并行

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

    def forward(
            self,
            forward_batch_info: ForwardBatchInfo,
            hidden_state: torch.Tensor,
            prev_topk_indices: torch.Tensor | None = None,
            force_reuse_topk: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

        if force_reuse_topk or not self.indexer:
            topk_indices = prev_topk_indices
        else:
            topk_indices = self.indexer(
                forward_batch_info,
                hidden_state,
                q_a_normed_out,
                q_a_normed_scale,
            )
        q_out_flat = q_out.reshape(-1, q_out.shape[-2], q_out.shape[-1])
        alignment_tensors = {
            "attention_q_input_quantized": q_input_quantized,
            "attention_q_input_scale": q_input_scale,
            "attention_q_a_projection": q_a_proj_out,
            "attention_kv_a_projection": kv_a_out,
            # rms_norm_dynamic_mxfp8 returns FP8 data plus one E8M0 scale
            # per 32 values.  The comparison script dequantizes this pair
            # before comparing it with Native's BF16 q_lora tensor.
            "attention_q_a_norm_quantized": q_a_normed_out,
            "attention_q_a_norm_scale": q_a_normed_scale,
            "attention_q_b_output": q_b_proj_out.reshape(
                -1, self.num_heads, self.qk_head_dim
            ),
            "attention_q_nope_absorbed": q_out_flat[..., : self.kv_lora_rank],
            "attention_q_rope_output": q_out_flat[..., self.kv_lora_rank :],
            "attention_q_absorbed": q_out_flat,
            # Do not torch.sort here: this code runs during DAG capture, before
            # quant_lightning_indexer has populated its output. Canonicalize
            # row order offline in the comparison script instead.
            "attention_topk_indices": topk_indices.reshape(
                -1, topk_indices.shape[-1]
            ),
        }
        if self.indexer:
            alignment_tensors.update(self.indexer._alignment_tensors)

        attn_output = ops.kv_quant_sparse_flash_attention(
            q_out,
            kvkr_cache,
            kvkr_cache,
            topk_indices,
            forward_batch_info.block_tables,
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            self.qk_head_dim ** -0.5,
            3,
            self.qk_rope_head_dim,
            contiguous_indices=getattr(forward_batch_info, "short_context_indices", None) is not None,
        )

        # todo, (B, S, N, D) -> (B * S, N, D)
        attn_output = attn_output.reshape(-1, *attn_output.shape[2:])
        alignment_tensors["attention_latent_output"] = attn_output

        attn_mm_output = ops.matmul_transpose(attn_output, self.w_vc)
        alignment_tensors["attention_value_output"] = attn_mm_output

        # todo
        attn_mm_output = attn_mm_output.reshape(attn_mm_output.shape[0], -1)

        attn_mm_fp8_out, attn_mm_fp8_scale = ops.dynamic_mx_quant(
            attn_mm_output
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
