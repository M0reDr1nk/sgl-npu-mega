"""GLM-5.3-Flash NextN Draft tensor path, MLA projections, paged attention, and KPool indexer."""

from functools import partial

import torch
from torch.nn import functional as F

from sgl_npu_mega.layers.mtp_decoder import MtpDecoderLayer
from sgl_npu_mega.layers.mtp_decoder import rms_norm as _rms_norm
from sgl_npu_mega.layers.quant_linear import mx_linear, mxfp8_projection, native_mx_linear_weights

from .glm53_flash_bridge import MAX_SERVING_BATCH_SIZE, ModelArgsGLM5_3Flash
from .glm53_flash_cache import cast_tensor
from .glm53_flash_model import _dense_rms_mx_quant_tile_supported, _npu_sparse_mla
from .glm53_flash_model import _rms_norm as _biased_rms_norm
from .glm53_flash_session import tp_sum as _glm53_flash_draft_sum


class Glm53FlashDraftDecoder(MtpDecoderLayer):
    """Bind GLM-5.3-Flash Native NextN MoE and TP reductions onto ``layers.mtp_decoder.MtpDecoderLayer``."""

    def __init__(self, native, attention, moe_local, attention_sum, moe_sum, *, fuse_input_norm=False):
        layer = native.decoder
        if not layer.is_nextn or not layer.is_layer_sparse:
            raise ValueError("GLM-5.3-Flash Draft requires the Native NextN MoE decoder")
        super().__init__(
            (layer.input_layernorm, layer.post_attention_layernorm, native.shared_head.norm),
            attention, moe_local, attention_sum, moe_sum,
            fuse_input_norm=fuse_input_norm, hidden_size=ModelArgsGLM5_3Flash.hidden_size,
        )

    @classmethod
    def from_native(cls, native, attention, *, fuse_input_norm=False):
        from sglang.srt.layers.moe.utils import post_experts_reduction_group, post_experts_sum_is_one_all_reduce
        from sglang.srt.runtime_context import get_parallel

        from .glm53_flash_moe import Glm53FlashLocalMoE

        layer, parallel = native.decoder, get_parallel()
        moe = Glm53FlashLocalMoE(layer.mlp)
        if parallel.attn_tp_size == 1 and layer.mlp.tp_size == 1 and parallel.moe_ep_size == 1:
            return cls(native, attention, moe, lambda x: x, lambda x: x, fuse_input_norm=fuse_input_norm)
        if (
            parallel.attn_tp_size != layer.mlp.tp_size or parallel.moe_ep_size != 1
            or getattr(layer.self_attn, "defer_cp_decode_attn_tp", False) or not post_experts_sum_is_one_all_reduce()
        ):
            raise ValueError("GLM-5.3-Flash Draft requires full-width Native attention and MoE TP sums")
        from .glm53_flash_session import flash_tp_device_group

        return cls(
            native, attention, moe,
            partial(_glm53_flash_draft_sum, group_name=flash_tp_device_group(parallel.attn_tp_group).group_name),
            partial(_glm53_flash_draft_sum, group_name=flash_tp_device_group(post_experts_reduction_group()).group_name),
            fuse_input_norm=fuse_input_norm,
        )

    def __call__(self, hidden, slots, pages, query_lengths, kv_lengths, carry):
        return super().__call__(hidden, slots, pages, query_lengths, kv_lengths, carried_indices=carry)


def glm53_flash_draft_capture_ops(rows=1):
    from sgl_npu_mega.operators.native.clipped_swiglu import clipped_swiglu
    from sgl_npu_mega.operators.native.matmul_v3 import MatMulV3
    from sgl_npu_mega.operators.native.moe_gating_topk import MoeGatingTopK
    from sgl_npu_mega.operators.native.moe_init_routing_v3 import MoeInitRoutingV3
    from sgl_npu_mega.operators.native.scatter_nd_update import ScatterNdUpdate
    from sgl_npu_mega.operators.native.sparse_flash_attention import sparse_flash_attention_rope0
    from sgl_npu_mega.operators.native.swiglu_group_quant import swiglu_group_quant

    from .glm53_flash_ops import (
        Glm53FlashDraftBF16MatMul,
        Glm53FlashDraftPrefixMatMul,
        Glm53FlashDraftVocabMatMul,
        Glm53FlashFinalize,
        Glm53FlashGroupedMatmul,
        Glm53FlashHeadMatMul,
        Glm53FlashKVScatter,
        Glm53FlashMoeGatingTopK,
        Glm53FlashRoute,
        Glm53FlashRouterMatMul,
    )

    matmuls = [Glm53FlashDraftPrefixMatMul, *Glm53FlashDraftBF16MatMul, *Glm53FlashRouterMatMul, *Glm53FlashDraftVocabMatMul, *MatMulV3]
    return {
        **{name: matmuls for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")},
        "npu::npu_scatter_nd_update_": (0, {**ScatterNdUpdate, ("bfloat16", 3): Glm53FlashKVScatter}),
        "npu::npu_sparse_flash_attention": sparse_flash_attention_rope0(),
        "npu::npu_transpose_batchmatmul": Glm53FlashHeadMatMul,
        "npu::npu_clipped_swiglu": clipped_swiglu(max_gate_up=4096),
        "npu::swiglu_group_quant": swiglu_group_quant(routed_rows=rows * 8, num_experts=ModelArgsGLM5_3Flash.n_routed_experts),
        "npu::npu_moe_gating_top_k": [Glm53FlashMoeGatingTopK, MoeGatingTopK],
        "npu::npu_moe_init_routing_v2": [Glm53FlashRoute, *MoeInitRoutingV3],
        "npu::npu_moe_finalize_routing": Glm53FlashFinalize,
        "npu::npu_grouped_matmul": Glm53FlashGroupedMatmul,
    }


class Glm53FlashDraftMLA:
    """Use a caller-owned latent pool and already planned Native attention inputs."""

    def __init__(self, latent, q_rope, k_rope, *, scale):
        if (
            latent.dtype != torch.bfloat16 or latent.ndim != 4 or not latent.shape[0]
            or latent.shape[1] not in (128, 512) or latent.shape[2:] != (1, 512) or not latent.is_contiguous()
            or k_rope.shape != (*latent.shape[:-1], 64) or q_rope.ndim != 3 or q_rope.shape[-1] != 64
            or any(t.dtype != latent.dtype or t.device != latent.device or not t.is_contiguous() for t in (q_rope, k_rope))
        ):
            raise ValueError("GLM-5.3-Flash Draft needs contiguous BF16 RoPE0 MLA storage")
        self.latent, self.slots, self.q_rope, self.k_rope, self.scale = latent, latent.view(-1, 1, 512), q_rope, k_rope, scale

    @property
    def borrowed(self):
        return self.slots, self.q_rope, self.k_rope

    @property
    def cache_writes(self):
        return (self.slots,)

    def __call__(self, query, update, write_slots, indices, pages, query_lengths, lengths):
        if query.ndim != 3:
            raise ValueError("GLM-5.3-Flash Draft MLA expects token-major queries")
        rows = query.shape[0]
        if (
            not 1 <= rows <= MAX_SERVING_BATCH_SIZE or query.shape != (*self.q_rope.shape[:-1], 512)
            or update.shape != (rows, 1, 512) or write_slots.shape != (rows,) or write_slots.dtype not in (torch.int32, torch.int64)
            or indices.ndim != 3 or indices.shape[:2] != (rows, 1) or not indices.shape[2]
            or pages.ndim != 2 or pages.shape[0] != rows or not pages.shape[1] or query_lengths.shape != (rows,) or lengths.shape != (rows,)
            or any(t.device != self.latent.device for t in (query, update, write_slots, indices, pages, query_lengths, lengths))
            or any(t.dtype != torch.bfloat16 for t in (query, update))
            or any(t.dtype != torch.int32 for t in (indices, pages, query_lengths, lengths))
        ):
            raise ValueError("GLM-5.3-Flash Draft MLA input does not match its cache or attention metadata")
        if query.device.type != "npu":
            slots = write_slots.long()
            if bool(((slots < 0) | (slots >= self.slots.shape[0])).any()):
                raise ValueError("GLM-5.3-Flash Draft MLA slot is outside the latent cache")
            self.slots.index_copy_(0, slots, update)
            # CPU reference uses logical indices and the physical cache page size.
            page_size, positions = self.latent.shape[1], indices.squeeze(-2)
            offsets = positions.div(page_size, rounding_mode="floor")
            valid = (positions >= 0) & (positions < lengths[:, None]) & (offsets < pages.shape[1])
            page_ids = pages.gather(1, offsets.clamp(0, pages.shape[1] - 1).long())
            valid = valid & (page_ids >= 0) & (page_ids < self.latent.shape[0])
            selected = self.latent[page_ids.where(valid, 0).long(), positions.remainder(page_size).long(), 0]
            values = torch.where(valid[..., None], selected.float(), 0.0)
            scores = (torch.einsum("thd,tkd->thk", query.float(), values) * self.scale).masked_fill(~valid[:, None, :], -torch.inf)
            scores = torch.where(valid.any(dim=-1)[:, None, None], scores, 0.0)
            return torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), values).to(query.dtype)
        import torch_npu

        slots = cast_tensor(write_slots, torch.int64)
        cache = torch_npu.npu_scatter_nd_update_(self.slots, slots.view(rows, 1), update)
        return _npu_sparse_mla(query, cache.view_as(self.latent), indices, pages, query_lengths, lengths, self.q_rope, self.k_rope, scale=self.scale)


class Glm53FlashDraftAttention:
    """Compose local NextN MLA projection and sparse read/write using Draft Extend seeded TopK indices."""

    def __init__(self, projections, mla):
        self.projections, self.mla = projections, mla

    def __call__(self, hidden, write_slots, pages, query_lengths, kv_lengths, *index_metadata, carried_indices=None, input_norm=None):
        width = ModelArgsGLM5_3Flash.index_topk + ModelArgsGLM5_3Flash.index_kpool - 1
        if (
            carried_indices is None or index_metadata or carried_indices.shape != (hidden.shape[0], width)
            or carried_indices.dtype != torch.int32 or carried_indices.device != hidden.device or not carried_indices.is_contiguous()
        ):
            raise ValueError("GLM-5.3-Flash Draft needs a packed Native KPool carry")
        _, query, update = self.projections.prepare(hidden, need_index_query=False, input_norm=input_norm)
        return self.projections.finish_local(self.mla(query, update, write_slots, carried_indices.unsqueeze(1), pages, query_lengths, kv_lengths))


def _weight(module, shape, device, name, *, allow_bias=False):
    w, biased = getattr(module, "weight", None), getattr(module, "bias", None) is not None
    if w is None or w.shape != shape or w.dtype != torch.bfloat16 or w.device != device or not w.is_contiguous() or (biased and not allow_bias):
        raise ValueError(f"GLM-5.3-Flash NextN {name} expected contiguous BF16 {shape} on {device}; bias={biased}")
    return w.detach()


def _norm_parameters(module, width, device, name):
    weight, bias = _weight(module, (width,), device, name, allow_bias=True), getattr(module, "bias", None)
    if bias is not None:
        if bias.shape != weight.shape or bias.device != device or bias.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"GLM-5.3-Flash NextN {name} has an incompatible ModelSlim bias")
        bias = bias.detach() if torch.count_nonzero(bias).item() else None
    return weight, bias, module.variance_epsilon


def _normalized(value, weight, bias, epsilon):
    return _biased_rms_norm(value, weight, epsilon, bias)


def _head_projection(value, weight, *, transpose_weight=False):
    if value.device.type == "npu":
        import torch_npu

        return torch_npu.npu_transpose_batchmatmul(
            value, weight, perm_x1=(1, 0, 2), perm_x2=(0, 2, 1) if transpose_weight else (0, 1, 2), perm_y=(1, 0, 2),
        )
    return torch.bmm(value.transpose(0, 1), weight.transpose(1, 2) if transpose_weight else weight).transpose(0, 1).contiguous()


def _linear_weights(module, out, inner, device, name):
    if module.weight.dtype == torch.bfloat16:
        return _weight(module, (out, inner), device, name), None
    weight, scale = native_mx_linear_weights(module)
    if weight.shape != (inner, out) or weight.device != device or getattr(module, "bias", None) is not None:
        raise ValueError("GLM-5.3-Flash NextN MXFP8 linear weights do not match their local slice")
    return weight, scale


def _linear(value, weight, scale):
    return F.linear(value, weight) if scale is None else mx_linear(value, weight, scale)


def _rms_mx(value, gamma, epsilon):
    import torch_npu

    q, s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(value, gamma, epsilon=epsilon, dst_type=torch.float8_e4m3fn)
    return q, s


class Glm53FlashDraftMLAProjections:
    """Bind Native rank-local NextN weights and prepare the absorbed matrices."""

    @staticmethod
    def validate_weights(attention):
        heads = attention.num_local_heads
        if (
            heads not in (8, 16, 32, 64)
            or (attention.q_lora_rank, attention.kv_lora_rank, attention.qk_nope_head_dim, attention.qk_rope_head_dim, attention.v_head_dim) != (1536, 512, 256, 0, 256)
            or getattr(attention, "attention_output_gate", None) is not None
        ):
            raise ValueError("GLM-5.3-Flash NextN projection shape or output gate is unsupported")
        packed = attention.fused_qkv_a_proj_with_mqa
        device = packed.weight.device
        weight, scale = _linear_weights(packed, 2048, 4096, device, "Q-A/KV-A")
        q_b = _linear_weights(attention.q_b_proj, heads * 256, 1536, device, "Q-B")
        output = _linear_weights(attention.o_proj, 4096, heads * 256, device, "O")
        absorb_k, absorb_v = attention.w_kc, attention.w_vc
        if (
            absorb_k is None or absorb_v is None or absorb_k.shape != (heads, 256, 512) or absorb_v.shape != (heads, 512, 256)
            or any(w.dtype != torch.bfloat16 or w.device != device for w in (absorb_k, absorb_v))
        ):
            raise ValueError("GLM-5.3-Flash NextN KV-B absorption must use BF16 Native shards")
        return weight, scale, q_b, output

    def __init__(self, attention, *, max_rows=MAX_SERVING_BATCH_SIZE, fused_qkv_split=False):
        self.heads, self.max_rows, self.fused_qkv_split, self.fuse_norm = attention.num_local_heads, max_rows, fused_qkv_split, True
        weight, scale, q_b, output = self.validate_weights(attention)
        device = weight.device
        self.qkv_a, self.qkv_a_scale = (weight, scale) if fused_qkv_split else (None, None)
        self.q_a, self.kv_a = weight.split((1536, 512), dim=int(scale is not None))
        self.q_a_scale, self.kv_a_scale = (None, None) if scale is None else scale.split((1536, 512), dim=1)
        # Verify borrows the packed pair. Draft needs an independent zero-offset KV tail.
        if not fused_qkv_split:
            if scale is not None:
                self.kv_a = self.kv_a.t().clone(memory_format=torch.contiguous_format).t()
                self.kv_a_scale = self.kv_a_scale.transpose(0, 1).clone(memory_format=torch.contiguous_format).transpose(0, 1)
            elif self.kv_a.storage_offset():
                self.kv_a = self.kv_a.clone(memory_format=torch.contiguous_format)
        self.q_b, self.q_b_scale = q_b
        self.o, self.o_scale = output
        self.q_norm, self.q_norm_bias, self.q_eps = _norm_parameters(attention.q_a_layernorm, 1536, device, "Q-A RMSNorm")
        self.kv_norm, self.kv_norm_bias, self.kv_eps = _norm_parameters(attention.kv_a_layernorm, 512, device, "KV-A RMSNorm")

        absorb_k, absorb_v = attention.w_kc, attention.w_vc
        physical_k = absorb_k.detach().transpose(1, 2)
        self.transpose_absorb_k = self.heads == 8 and physical_k.is_contiguous() and physical_k.storage_offset() == 0
        if self.transpose_absorb_k and device.type == "npu":
            import torch_npu

            self.transpose_absorb_k = torch_npu.get_npu_format(physical_k) == 2
        self.absorb_k = physical_k if self.transpose_absorb_k else absorb_k.detach().contiguous()
        self.absorb_v = absorb_v.detach().contiguous()

    @property
    def borrowed(self):
        base = (self.qkv_a,) if self.fused_qkv_split else (self.q_a, self.kv_a)
        opt = (self.qkv_a_scale,) if self.fused_qkv_split else (self.q_a_scale, self.kv_a_scale)
        opt = (*opt, self.q_b_scale, self.o_scale, self.q_norm_bias, self.kv_norm_bias)
        return (*base, self.q_b, self.o, self.q_norm, self.kv_norm, self.absorb_k, self.absorb_v, *(t for t in opt if t is not None))

    def prepare(self, hidden, *, need_index_query=True, input_norm=None, capture=None):
        if hidden.ndim != 2 or hidden.shape[1] != 4096 or not 1 <= hidden.shape[0] <= self.max_rows or hidden.dtype != torch.bfloat16 or hidden.device != self.q_a.device:
            raise ValueError(f"GLM-5.3-Flash NextN MLA requires 1..{self.max_rows} BF16 hidden rows")
        if self.fused_qkv_split and input_norm is None:
            raw_qkv = _linear(hidden, self.qkv_a, self.qkv_a_scale)
            if capture is not None:
                from .glm53_flash_ops import record_glm53_flash_verify_split

                raw_q, raw_kv = record_glm53_flash_verify_split(capture, raw_qkv, (1536, 512))
            else:
                raw_q, raw_kv = (p.contiguous() for p in raw_qkv.split((1536, 512), dim=-1))
        elif (
            self.q_a_scale is not None and input_norm is not None and hidden.device.type == "npu"
            and _dense_rms_mx_quant_tile_supported(hidden.shape[0], hidden.device)
        ):
            x, x_scale = _rms_mx(hidden, *input_norm)
            raw_q, raw_kv = mxfp8_projection(x, self.q_a, x_scale, self.q_a_scale, torch.bfloat16), mxfp8_projection(x, self.kv_a, x_scale, self.kv_a_scale, torch.bfloat16)
        else:
            if input_norm is not None:
                hidden = _rms_norm(hidden, *input_norm)
            raw_q, raw_kv = _linear(hidden, self.q_a, self.q_a_scale), _linear(hidden, self.kv_a, self.kv_a_scale)
        update = _normalized(raw_kv, self.kv_norm, self.kv_norm_bias, self.kv_eps).unsqueeze(1)
        if (
            self.fuse_norm and hidden.device.type == "npu" and self.q_b_scale is not None
            and self.q_norm_bias is None and not need_index_query and _dense_rms_mx_quant_tile_supported(hidden.shape[0], hidden.device)
        ):
            q_lora = None
            quantized, scale = _rms_mx(raw_q, self.q_norm, self.q_eps)
            query = mxfp8_projection(quantized, self.q_b, scale, self.q_b_scale, torch.bfloat16)
        else:
            q_lora = _normalized(raw_q, self.q_norm, self.q_norm_bias, self.q_eps)
            if capture is not None and need_index_query and hasattr(capture, "retain_output"):
                capture.retain_output(q_lora)
            query = _linear(q_lora, self.q_b, self.q_b_scale)
        return q_lora, _head_projection(query.view(hidden.shape[0], self.heads, 256), self.absorb_k, transpose_weight=self.transpose_absorb_k), update

    def finish_local(self, latent_output):
        if latent_output.ndim != 3 or latent_output.shape[1:] != (self.heads, 512) or latent_output.dtype != torch.bfloat16 or latent_output.device != self.o.device:
            raise ValueError("GLM-5.3-Flash NextN MLA output does not match its local heads")
        return _linear(_head_projection(latent_output, self.absorb_v).reshape(latent_output.shape[0], -1), self.o, self.o_scale)
