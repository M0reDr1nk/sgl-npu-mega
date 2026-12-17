"""GLM-5.3-Flash decoder layers and target model over borrowed host weights."""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F

from sgl_npu_mega.layers.quant_linear import mx_linear, native_mx_linear_weights

from .glm53_flash_bridge import MAX_VERIFY_TOKENS
from .glm53_flash_cache import AscendDecodeKDALayer, AscendVerifyKDALayer, _causal_update, cast_tensor, mask_glm53_flash_kda
from .glm53_flash_kpool import apply_glm53_flash_draft_kpool_write, apply_glm53_flash_kpool_write
from .glm53_flash_mtp_decoder import rms_norm as _base_rms_norm
from .glm53_flash_moe import (
    MTP5_BS16_ROWS,
    Glm53FlashLocalMoE,
    extract_glm53_flash_mx_mlp_weights,
    forward_glm53_flash_fused_mx_mlp,
)

_SUPPORTED_KDA_QKV_B = frozenset(((3072, 8), (6144, 16), (12288, 32), (24576, 64)))


def record_glm53_flash_mhc_pre_sinkhorn(capture, residual, phi, alpha, bias, *, norm_eps, hc_eps):
    from sgl_npu_mega.operators.native.mhc_pre_sinkhorn import MhcPreSinkhorn

    return MhcPreSinkhorn.capture_inputs(
        capture, (residual.view(-1, 4, 4096), phi, alpha, bias),
        attributes={"hc_mult": 4, "num_iters": 20, "hc_eps": hc_eps, "norm_eps": norm_eps, "need_backward": False},
    )[:3]


def _dense_rms_mx_quant_tile_supported(rows, device):
    try:
        from sgl_npu_mega.operators.native.toolkit import _vector_core_count

        cores = _vector_core_count(device.index if device.index is not None else torch.npu.current_device())
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
        return False
    return cores > 0 and rows > 0 and (rows <= cores or rows % cores == 0)


def _npu_sparse_mla(query, latent, indices, pages, query_lengths, kv_lengths, q_rope, k_rope, *, scale, capture=None):
    import torch_npu

    arguments = dict(
        query=query, key=latent, value=latent, sparse_indices=indices, block_table=pages,
        actual_seq_lengths_query=query_lengths, actual_seq_lengths_kv=kv_lengths, query_rope=q_rope, key_rope=k_rope,
        scale_value=scale, sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND",
        sparse_mode=3, attention_mode=2, return_softmax_lse=False,
    )
    if capture is None:
        return torch_npu.npu_sparse_flash_attention(**arguments)[0]
    from bladert.graph.capture import UnsupportedNativeCapture

    from sgl_npu_mega.operators.native.sparse_flash_attention import sparse_flash_attention_rope0

    try:
        return sparse_flash_attention_rope0().capture_torch(capture, torch.ops.npu.npu_sparse_flash_attention.default, (), arguments)[0]
    except UnsupportedNativeCapture as exc:
        detail = ", ".join(f"{n}={tuple(t.shape)}/{t.stride()}/{t.dtype}" for n, t in (
            ("query", query), ("latent", latent), ("indices", indices), ("pages", pages), ("query_lengths", query_lengths), ("kv_lengths", kv_lengths),
        ))
        raise UnsupportedNativeCapture(f"{exc}; {detail}, scale={scale}") from exc


def detach_zero_offset(tensor: torch.Tensor) -> torch.Tensor:
    """Break ``_base`` view chains over multi-layer pools so Blade does not fold non-zero offsets to layer 0."""
    return tensor.detach() if isinstance(getattr(tensor, "_base", None), torch.Tensor) and tensor.storage_offset() != 0 else tensor


def _effective_norm_bias(norm) -> torch.Tensor | None:
    """Ignore all-zero ModelSlim biases at build time to elide redundant Add nodes."""
    raw = getattr(norm, "bias", None)
    return raw.detach() if isinstance(raw, torch.Tensor) and bool(torch.count_nonzero(raw).item()) else None


def _rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float, bias: torch.Tensor | None = None) -> torch.Tensor:
    out = _base_rms_norm(hidden, weight, eps)
    if bias is None:
        return out
    # Cast before Add dispatch so the capture mode records both conversions.
    dtype = torch.promote_types(out.dtype, bias.dtype)
    return cast_tensor(cast_tensor(out, dtype) + cast_tensor(bias, dtype), hidden.dtype)


def _index_cast(bindings, tensor, dtype):
    if tensor.dtype == dtype:
        return tensor
    cache = getattr(bindings, "_index_cast_cache", None)
    if cache is None:
        return cast_tensor(tensor, dtype)
    # Runner slots can return a fresh view of the same static prefix per layer.
    key = (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, dtype)
    if key not in cache:
        cache[key] = cast_tensor(tensor, dtype)
    return cache[key]


def _extract_linear_weights(linear) -> tuple[torch.Tensor, torch.Tensor | None]:
    try:
        return native_mx_linear_weights(linear)
    except (AttributeError, ValueError):
        w = getattr(linear, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_contiguous():
            raise ValueError(f"Unsupported linear weight layout on {type(linear).__name__}")
        return w.detach(), None


def _apply_linear(hidden: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    return mx_linear(hidden, weight, scale) if scale is not None else F.linear(hidden, weight)


class Glm53FlashMhc:
    """Per-layer 4-stream mHC hyper-connection module with explicit residual/coefficient flow."""

    def __init__(self, layer, *, layer_id: int, is_sparse_mlp: bool):
        self.layer_id, self.is_sparse_mlp = layer_id, is_sparse_mlp
        cfg = getattr(layer, "config", None)
        self.norm_eps, self.hc_eps = float(getattr(cfg, "rms_norm_eps", 1e-5)), float(getattr(cfg, "hc_eps", 1e-6))
        self.hc_mult, self.hc_sinkhorn_iters = int(getattr(cfg, "hc_mult", 4)), int(getattr(cfg, "hc_sinkhorn_iters", 20))
        if (self.hc_mult, self.hc_sinkhorn_iters) != (4, 20):
            raise ValueError(f"GLM-5.3-Flash mHC requires hc_mult=4, hc_sinkhorn_iters=20, got ({self.hc_mult}, {self.hc_sinkhorn_iters})")
        self.attn_weights = self._extract_stage_weights(layer, "attn")
        self.ffn_weights = self._extract_stage_weights(layer, "ffn")
        in_norm, post_norm = layer.input_layernorm, layer.post_attention_layernorm
        self.in_norm_weight, self.in_norm_eps, self.in_norm_bias = in_norm.weight.detach(), float(in_norm.variance_epsilon), _effective_norm_bias(in_norm)
        self.post_norm_weight, self.post_norm_eps, self.post_norm_bias = post_norm.weight.detach(), float(post_norm.variance_epsilon), _effective_norm_bias(post_norm)
        self._dense_rms_mx_enabled = (
            not is_sparse_mlp and self.post_norm_bias is None
            and self.post_norm_weight.dtype == torch.bfloat16 and self.post_norm_weight.shape == (4096,)
            and self.post_norm_weight.is_contiguous() and self.post_norm_eps == self.norm_eps
        )

    @staticmethod
    def _extract_stage_weights(layer, stage: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = tuple(getattr(layer, f"hc_{stage}_{s}") for s in ("fn", "scale", "base"))
        if any(
            not isinstance(w, torch.Tensor) or w.dtype != torch.float32 or not w.is_contiguous() or tuple(w.shape) != shape
            for w, shape in zip(weights, ((24, 16384), (3,), (24,)), strict=True)
        ):
            raise ValueError(f"GLM-5.3-Flash mHC {stage} weights do not match expected FP32 layout")
        return tuple(w.detach() for w in weights)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.attn_weights, *self.ffn_weights, self.in_norm_weight, self.post_norm_weight,
            *(opt for opt in (self.in_norm_bias, self.post_norm_bias) if opt is not None),
        )

    @staticmethod
    def expand_streams(hidden: torch.Tensor) -> torch.Tensor:
        return hidden.repeat(1, 4)

    @staticmethod
    def contract_streams(residual: torch.Tensor) -> torch.Tensor:
        return residual.view(residual.shape[0], 4, 4096).mean(dim=1)

    @staticmethod
    def apply_post(capture, hidden: torch.Tensor, residual: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor) -> torch.Tensor:
        from sgl_npu_mega.operators.native.mhc_post import MhcPost

        rows = hidden.shape[0]
        return MhcPost.capture_inputs(
            capture, (residual.view(rows, 4, 4096), h_res.view(rows, 4, 4), hidden, h_post.view(rows, 4)),
        )[0].view(rows, 16384)

    def attn_pre(self, capture, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden, post, mix = record_glm53_flash_mhc_pre_sinkhorn(
            capture, residual, *self.attn_weights, norm_eps=self.norm_eps, hc_eps=self.hc_eps,
        )
        return _rms_norm(hidden, self.in_norm_weight, self.in_norm_eps, bias=self.in_norm_bias), mix.flatten(1), post

    def attn_post_to_ffn_pre(
        self, capture, attn_out: torch.Tensor, residual: torch.Tensor,
        h_res_a: torch.Tensor, h_post_a: torch.Tensor, *, allow_dense_mxfp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        updated = self.apply_post(capture, attn_out, residual, h_res_a, h_post_a)
        hidden, post, mix = record_glm53_flash_mhc_pre_sinkhorn(
            capture, updated, *self.ffn_weights, norm_eps=self.norm_eps, hc_eps=self.hc_eps,
        )
        h_res_f = mix.flatten(1)
        if allow_dense_mxfp8 and self._dense_rms_mx_enabled and (
            hidden.shape[0] == MTP5_BS16_ROWS or _dense_rms_mx_quant_tile_supported(hidden.shape[0], hidden.device)
        ):
            import torch_npu
            from bladert.graph.capture import UnsupportedNativeCapture

            try:
                y_q, y_s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
                    hidden, self.post_norm_weight, epsilon=self.post_norm_eps, dst_type=torch.float8_e4m3fn,
                )
                return hidden, updated, h_res_f, post, (y_q, y_s)
            except UnsupportedNativeCapture:
                pass
        return _rms_norm(hidden, self.post_norm_weight, self.post_norm_eps, bias=self.post_norm_bias), updated, h_res_f, post, None

    def ffn_post_to_next_attn_pre(
        self, capture, ffn_out: torch.Tensor, residual: torch.Tensor,
        h_res_f: torch.Tensor, h_post_f: torch.Tensor, next_mhc: Glm53FlashMhc,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        updated = self.apply_post(capture, ffn_out, residual, h_res_f, h_post_f)
        next_attn_in, next_h_res, next_h_post = next_mhc.attn_pre(capture, updated)
        return next_attn_in, updated, next_h_res, next_h_post


class Glm53FlashKDA:
    """Standalone per-layer KDA linear attention module (34 layers, zero host mutation)."""

    @staticmethod
    def validate_geometry(attn, layer_id):
        core = attn.attn
        heads, dim = int(core.num_v_heads), int(core.head_v_dim)
        if (
            heads not in (8, 16, 32, 64) or dim != 128
            or (core.head_q_dim, core.head_k_dim) != (128, 128)
            or (core.num_q_heads, core.num_k_heads) != (heads, heads)
            or getattr(core, "bias", None) is not None
        ):
            raise ValueError(f"Unsupported GLM-5.3-Flash KDA geometry at layer={layer_id}")
        lb = getattr(core, "lower_bound", None)
        if not isinstance(lb, (int, float)) or not math.isfinite(lb) or lb >= 0:
            raise ValueError(f"Unsupported KDA lower_bound={lb!r} at layer={layer_id}")
        conv_w = core.conv_weights
        if not isinstance(conv_w, torch.Tensor) or conv_w.shape != (3 * heads * dim, 4):
            raise ValueError(f"Unsupported KDA conv_weights shape at layer={layer_id}")
        o_norm = attn.o_norm
        if (
            not isinstance(getattr(o_norm, "weight", None), torch.Tensor) or o_norm.weight.shape != (128,)
            or getattr(o_norm, "bias", None) is not None or getattr(o_norm, "activation", None) != "sigmoid"
            or getattr(o_norm, "eps", None) != 1e-5
        ):
            raise ValueError(f"Unsupported KDA o_norm at layer={layer_id}")

    @staticmethod
    def _host_projection(attn):
        return attn if getattr(attn, "do_fuse_qkvbfg", False) or getattr(attn, "fuse_bfg", False) else None

    @classmethod
    def validate_weights(cls, attn, layer_id):
        cls.validate_geometry(attn, layer_id)
        if cls._host_projection(attn) is None:
            for name in cls.PROJECTIONS:
                _extract_linear_weights(getattr(attn, name + "_proj"))
        _extract_linear_weights(attn.o_proj)

    PROJECTIONS = ("qkv", "b", "f_a", "g_a", "f_b", "g_b")
    qkv_weight: torch.Tensor
    qkv_scale: torch.Tensor | None
    b_weight: torch.Tensor
    b_scale: torch.Tensor | None
    f_a_weight: torch.Tensor
    f_a_scale: torch.Tensor | None
    g_a_weight: torch.Tensor
    g_a_scale: torch.Tensor | None
    f_b_weight: torch.Tensor
    f_b_scale: torch.Tensor | None
    g_b_weight: torch.Tensor
    g_b_scale: torch.Tensor | None

    def __init__(self, attn, *, layer_id: int):
        self.layer_id, self.kda_core = layer_id, attn.attn
        self.validate_geometry(attn, layer_id)
        self.heads, self.dim = int(self.kda_core.num_v_heads), int(self.kda_core.head_v_dim)

        self._host_attn = self._host_projection(attn)
        self.fused_qkvbfg_weight: torch.Tensor | None = None
        self.fused_split_sizes: tuple[int, int, int, int] | None = None
        self.borrowed_proj_weights: list[torch.Tensor] = []

        if self._host_attn is None:
            for attr in self.PROJECTIONS:
                w, s = _extract_linear_weights(getattr(attn, attr + "_proj"))
                setattr(self, f"{attr}_weight", w)
                setattr(self, f"{attr}_scale", s)
                self.borrowed_proj_weights.extend((w, s) if s is not None else (w,))
            projs = (attn.qkv_proj, attn.b_proj, attn.f_a_proj, attn.g_a_proj)
            weights = (self.qkv_weight, self.b_weight, self.f_a_weight, self.g_a_weight)
            scales = (self.qkv_scale, self.b_scale, self.f_a_scale, self.g_a_scale)
            if (
                all(s is None for s in scales) and all(getattr(p, "bias", None) is None for p in projs)
                and all(w.dtype == torch.bfloat16 and w.is_contiguous() and w.ndim == 2 and w.shape[1] == 4096 for w in weights)
                and len({w.device for w in weights}) == 1
            ):
                qkv_w, b_w, fa_w, ga_w = (int(w.shape[0]) for w in weights)
                if (qkv_w, b_w) in _SUPPORTED_KDA_QKV_B and (fa_w, ga_w) == (128, 128):
                    self.fused_qkvbfg_weight = torch.cat([w.detach() for w in weights], dim=0).contiguous()
                    self.fused_split_sizes = (qkv_w, b_w, fa_w, ga_w)
        else:
            for name in ("fused_qkvbfg_a_proj", "fused_bfg_a_proj", "fused_fg_b_proj", "qkv_proj", "f_b_proj", "g_b_proj"):
                if (mod := getattr(attn, name, None)) is not None:
                    self.borrowed_proj_weights.extend(p.detach() for p in mod.parameters())

        conv_w = self.kda_core.conv_weights
        existing_conv_t = getattr(self.kda_core, "_conv_weights_t", None)
        self.conv_weight_t = (
            existing_conv_t.detach()
            if isinstance(existing_conv_t, torch.Tensor) and existing_conv_t.dtype == torch.bfloat16
            and existing_conv_t.shape == (4, 3 * self.heads * self.dim) and existing_conv_t.is_contiguous()
            else conv_w.detach().transpose(0, 1).to(torch.bfloat16).contiguous()
        )
        o_norm = attn.o_norm
        self.o_norm_weight_bf16 = o_norm.weight.detach().to(torch.bfloat16).contiguous()
        self.o_weight, self.o_scale = _extract_linear_weights(attn.o_proj)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.borrowed_proj_weights, self.conv_weight_t, self.o_norm_weight_bf16, self.o_weight,
            *(t for t in (self.fused_qkvbfg_weight, self.o_scale) if t is not None),
        )

    def _project_qkvbfg(self, capture, hidden: torch.Tensor):
        from .glm53_flash_ops import record_glm53_flash_verify_split

        if self.fused_qkvbfg_weight is not None and self.fused_split_sizes is not None:
            qkv, beta, f_a, g_a = record_glm53_flash_verify_split(capture, F.linear(hidden, self.fused_qkvbfg_weight), self.fused_split_sizes)
            return qkv, beta, _apply_linear(f_a, self.f_b_weight, self.f_b_scale), _apply_linear(g_a, self.g_b_weight, self.g_b_scale)
        if self._host_attn is not None:
            return self._host_attn.forward_qkvbfg(hidden, None)
        return (
            _apply_linear(hidden, self.qkv_weight, self.qkv_scale),
            _apply_linear(hidden, self.b_weight, self.b_scale),
            _apply_linear(_apply_linear(hidden, self.f_a_weight, self.f_a_scale), self.f_b_weight, self.f_b_scale),
            _apply_linear(_apply_linear(hidden, self.g_a_weight, self.g_a_scale), self.g_b_weight, self.g_b_scale),
        )

    def forward(self, capture, hidden: torch.Tensor, bindings, tp_sum) -> torch.Tensor:
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_ops import (
            record_glm53_flash_kda_onorm,
            record_glm53_flash_recurrent_kda_fused,
            record_glm53_flash_verify_split,
        )

        packed_decode = bindings.decode_mode and bindings.batch_size > 1
        if packed_decode:
            hidden = F.embedding(bindings.kda.token_order, hidden)
        qkv, beta_in, a_in, g_in = self._project_qkvbfg(capture, hidden)
        batch_size, tokens, heads, dim = bindings.batch_size, bindings.tokens, self.heads, self.dim
        width = tokens // batch_size
        a_3d, b_2d = a_in.reshape(tokens, heads, dim).contiguous(), beta_in.reshape(tokens, heads).contiguous()
        metadata, fused_params = bindings.kda, bindings.kda_fused_params.get(self.layer_id)
        if fused_params is None:
            raise UnsupportedNativeCapture(f"Missing KDA fused parameters for layer={self.layer_id}")

        layer_cache = bindings.linear.state_layer_cache(self.layer_id)
        if bindings.decode_mode:
            cache = AscendDecodeKDALayer.from_native_cache(layer_cache)
            conv_buf, state_pool = detach_zero_offset(cache.conv), detach_zero_offset(cache.temporal)
        else:
            if bindings.kda_preseed is None and not getattr(bindings, "kda_preseed_pairs", None):
                raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires batched Triton or eager preseed")
            cache = AscendVerifyKDALayer.from_native_cache(layer_cache)
            conv_buf, state_pool = detach_zero_offset(cache.conv), detach_zero_offset(cache.temporal_scratch.flatten(0, 1))
            direct = getattr(bindings, "kda_direct_state", False)
            if (
                getattr(bindings, "fuse_kda", False) and batch_size >= 1
                and (heads, dim) == (8, 128) and fused_params[2] == -5.0
            ):
                from .glm53_flash_ops import try_record_glm53_flash_kda_chain

                args = (
                    capture, qkv, beta_in, a_in, g_in, self.conv_weight_t, self.o_norm_weight_bf16,
                    fused_params, metadata, conv_buf, state_pool,
                )
                normed = try_record_glm53_flash_kda_chain(
                    *args, temporal=detach_zero_offset(cache.temporal),
                ) if direct else None
                if normed is None:
                    bindings.kda_preseed_required = True
                    normed = try_record_glm53_flash_kda_chain(*args)
                if normed is not None:
                    return tp_sum(_apply_linear(normed.reshape(tokens, heads * dim), self.o_weight, self.o_scale))
            bindings.kda_preseed_required = True

        conv = _causal_update(qkv.contiguous(), self.conv_weight_t, conv_buf, metadata.query_start, metadata.conv_slots, metadata.accepted)
        plane = heads * dim
        q, k, v = (p.reshape(tokens, heads, dim) for p in record_glm53_flash_verify_split(capture, conv, (plane, plane, plane)))
        if not (
            fused_params[2] == -5.0 and a_3d.dtype == torch.bfloat16 and b_2d.dtype in (torch.bfloat16, torch.float32)
            and a_3d.is_contiguous() and b_2d.is_contiguous()
        ):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash fused RecurrentKda unavailable at layer={self.layer_id}")
        out = record_glm53_flash_recurrent_kda_fused(
            capture, q, k, v, a_3d, b_2d, state_pool, metadata.bounds, metadata.indices, fused_params[0], fused_params[1],
        ).reshape(batch_size, width, heads, dim)
        if bindings.decode_mode or batch_size > 1:
            out = mask_glm53_flash_kda(out, metadata.invalid, bindings.kda_zero)
        normed = record_glm53_flash_kda_onorm(capture, out.reshape(tokens, heads, dim), g_in.reshape(tokens, heads, dim).contiguous(), self.o_norm_weight_bf16)
        if packed_decode:
            normed = F.embedding(metadata.inverse_order, normed.reshape(tokens, plane))
        return tp_sum(_apply_linear(normed.reshape(tokens, plane), self.o_weight, self.o_scale))


class Glm53FlashMLA:
    """Standalone per-layer RoPE0 MLA + IndexerKPool module (11 layers, zero host mutation)."""

    @staticmethod
    def validate_indexer(attn, layer_id):
        indexer = getattr(attn, "indexer", None)
        if (
            indexer is None or getattr(indexer, "index_kpool", None) != 4 or getattr(indexer, "index_topk", None) != 2048
            or not getattr(indexer, "index_kpool_compress", False) or getattr(indexer, "head_dim", None) != 128
            or getattr(indexer, "n_heads", None) != 32 or (getattr(indexer, "rope_head_dim", 0) > 0 and not getattr(indexer, "skip_rope", False))
        ):
            raise ValueError(f"GLM-5.3-Flash MLA requires RoPE0 KPool4/TopK2048 Indexer at layer={layer_id}")
        return indexer

    @classmethod
    def validate_weights(cls, attn, layer_id):
        from .glm53_flash_mtp import Glm53FlashDraftMLAProjections

        indexer = cls.validate_indexer(attn, layer_id)
        _extract_linear_weights(indexer.wq_b)
        Glm53FlashDraftMLAProjections.validate_weights(attn)

    def __init__(self, attn, *, layer_id: int):
        from .glm53_flash_mtp import Glm53FlashDraftMLAProjections

        self.layer_id, self.scaling = layer_id, float(attn.scaling)
        self.mla_projections = Glm53FlashDraftMLAProjections(attn, max_rows=MAX_VERIFY_TOKENS, fused_qkv_split=True)
        indexer = self.validate_indexer(attn, layer_id)
        self.indexer, self.index_n_heads, self.index_head_dim = indexer, int(indexer.n_heads), int(indexer.head_dim)
        self.weights_scale = float(self.index_n_heads**-0.5)
        self.wq_b_weight, self.wq_b_scale = _extract_linear_weights(indexer.wq_b)
        self.weights_proj_weight = indexer.weights_proj.weight.detach()
        self.weights_proj_weight_scaled = (self.weights_proj_weight * self.weights_scale).contiguous()
        self.k_norm_weight = indexer.k_norm.weight.detach().float().contiguous()
        bias = getattr(indexer.k_norm, "bias", None)
        self.k_norm_bias = bias.detach().float().contiguous() if bias is not None else None
        self.k_norm_eps = float(getattr(indexer.k_norm, "eps", 1e-6))
        self.wk_weight, self.compress_gate_weight = indexer.wk.weight.detach(), indexer.index_kpool_compress_gate.detach()
        self.ape = indexer.index_kpool_compress_ape.detach()
        self.ape_rows = tuple(self.ape[r:r + 1].detach().contiguous().clone() for r in range(self.ape.shape[0]))
        self.ape_3d = (
            self.ape.detach().contiguous().view(4, 1, 128).clone()
            if self.ape.shape == (4, 128) and self.ape.dtype == torch.float32
            else None
        )
        wk, gate_w = getattr(indexer, "wk", None), getattr(indexer, "index_kpool_compress_gate", None)
        wk_w = getattr(wk, "weight", None)
        self.fused_wk_gate = (
            torch.cat([wk_w.detach(), gate_w.detach()], dim=0).contiguous()
            if (wk is not None and getattr(wk, "bias", None) is None and isinstance(wk_w, torch.Tensor) and isinstance(gate_w, torch.Tensor)
                and wk_w.dtype == torch.bfloat16 and gate_w.dtype == torch.bfloat16 and wk_w.is_contiguous() and gate_w.is_contiguous()
                and tuple(wk_w.shape) == (128, 4096) and tuple(gate_w.shape) == (128, 4096) and wk_w.device == gate_w.device)
            else None
        )

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.mla_projections.borrowed, *self.indexer.parameters(), *self.indexer.buffers(),
            self.wq_b_weight, self.weights_proj_weight, self.weights_proj_weight_scaled, self.ape, *self.ape_rows,
            *(t for t in (self.ape_3d, self.wq_b_scale, self.fused_wk_gate, self.k_norm_weight, self.k_norm_bias) if t is not None),
        )

    def _normalize_key(self, key):
        shape = (self.index_head_dim,)
        weight, bias = self.k_norm_weight, self.k_norm_bias
        if (key.device.type == "npu" and key.dtype == torch.bfloat16 and bias is not None
                and weight.shape == bias.shape == shape and weight.dtype == bias.dtype == torch.float32):
            return torch.native_layer_norm(key, shape, weight, bias, self.k_norm_eps)[0]
        return cast_tensor(F.layer_norm(cast_tensor(key, weight.dtype), shape, weight, bias, self.k_norm_eps), key.dtype)

    def _project_key_gate(self, capture, hidden):
        from .glm53_flash_ops import record_glm53_flash_verify_split

        if self.fused_wk_gate is not None:
            return record_glm53_flash_verify_split(capture, F.linear(hidden, self.fused_wk_gate), (128, 128))
        return F.linear(hidden, self.wk_weight), F.linear(hidden, self.compress_gate_weight)

    def forward(self, capture, hidden: torch.Tensor, bindings, tp_sum) -> torch.Tensor:
        import torch_npu

        from .glm53_flash_ops import record_glm53_flash_kpool_read, try_record_dsa_masked_scatter

        tokens = bindings.tokens
        q_lora, query, kv_update = self.mla_projections.prepare(hidden, need_index_query=True, capture=capture)
        key, gate_score = self._project_key_gate(capture, hidden)
        hidden_w = cast_tensor(hidden, self.weights_proj_weight_scaled.dtype)
        weights = cast_tensor(F.linear(hidden_w, self.weights_proj_weight_scaled), torch.bfloat16).contiguous()
        key = self._normalize_key(key)
        idx_query = _apply_linear(q_lora, self.wq_b_weight, self.wq_b_scale).view(tokens, self.index_n_heads, self.index_head_dim)

        pool = bindings.full.token_to_kv_pool
        route = pool.layer_router.read(self.layer_id)
        index_view, index_layer = route.view, route.view_layer_id
        index_k_cache = detach_zero_offset(index_view.get_index_k_buffer(index_layer))
        tail_key, tail_score = (detach_zero_offset(t) for t in index_view.get_compress_tail_buffers(index_layer))
        if bindings.decode_mode:
            index_k_cache, _, _ = apply_glm53_flash_draft_kpool_write(
                (index_k_cache, tail_key, tail_score), key, gate_score, self.ape, bindings.kpool.addresses,
                capture=capture, slot_buffers=bindings.kpool.slot_buffers, ape_rows=self.ape_rows,
            )
        else:
            index_k_cache = apply_glm53_flash_kpool_write(
                index_k_cache, key, gate_score, tail_key, tail_score, self.ape, bindings.kpool.addresses,
                capture=capture, ape_rows=self.ape_rows, ape_3d=self.ape_3d,
                vectorized_buffers=bindings.kpool.vectorized_buffers,
            )
        topk_indices = record_glm53_flash_kpool_read(
            capture, idx_query, weights, index_k_cache, bindings.kpool_read.state,
            query_zero=bindings.kpool_read.query_zero, weights_zero=bindings.kpool_read.weights_zero,
        )
        kv_cache, _ = pool.get_kv_buffer(self.layer_id)
        kv_cache_clean = detach_zero_offset(kv_cache)
        output_slots = bindings._output_slots()
        written_kv = None
        if (kv_mask := getattr(bindings, "dsa_kv_mask", None)) is not None:
            written_kv = try_record_dsa_masked_scatter(
                capture, kv_cache_clean.view(-1, 512), output_slots, kv_mask, kv_update.view(tokens, 512),
                protect_zero=True,
            )
        if written_kv is None:
            written_kv = torch_npu.npu_scatter_nd_update_(
                kv_cache_clean.view(-1, 1, 512), _index_cast(bindings, output_slots, torch.int64).view(tokens, 1), kv_update,
            )
        full_md = bindings.full.forward_metadata
        latent = _npu_sparse_mla(
            query, written_kv.view_as(kv_cache_clean), topk_indices.unsqueeze(1), full_md.block_tables,
            _index_cast(bindings, full_md.actual_seq_lengths_q, torch.int32),
            _index_cast(bindings, full_md.seq_lens, torch.int32),
            bindings.full._a5_zero_rope(kv_cache, (tokens, self.mla_projections.heads, 64)),
            bindings.full._a5_zero_rope(kv_cache, (*kv_cache.shape[:-1], 64)),
            scale=self.scaling, capture=capture,
        )
        return tp_sum(self.mla_projections.finish_local(latent))


class Glm53FlashDenseMLP:
    """GLM-5.3-Flash Dense MLP module (layers 0/1/2) accepting optional MXFP8 pre-quantized input."""

    def __init__(self, mlp, *, layer_id: int):
        self.layer_id, self.mlp, self.extracted = layer_id, mlp, extract_glm53_flash_mx_mlp_weights(mlp)
        if self.extracted is None:
            raise ValueError(f"GLM-5.3-Flash Dense MLP requires MXFP8 weights at layer={layer_id}")

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.extracted[2:]

    def forward(self, capture, hidden: torch.Tensor, tp_sum, *, pre_quant: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        if (fused := forward_glm53_flash_fused_mx_mlp(capture, self.mlp, hidden, extracted=self.extracted, pre_quant=pre_quant)) is not None:
            return tp_sum(fused)
        if pre_quant is not None:
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture(f"GLM-5.3-Flash Dense layer={self.layer_id} failed to consume pre_quant MXFP8 input")
        import torch_npu

        w_gu, s_gu, w_down, s_down = self.extracted[6:10]
        limit = float(getattr(self.mlp, "swiglu_limit", 10.0))
        return tp_sum(mx_linear(torch_npu.npu_clipped_swiglu(mx_linear(hidden, w_gu, s_gu), -1, limit, -limit), w_down, s_down))


class Glm53FlashMoE:
    """GLM-5.3-Flash Sparse MoE module (layers 3..44) backed by zero-patch Glm53FlashLocalMoE."""

    def __init__(self, mlp, *, layer_id: int):
        self.layer_id = layer_id
        self.local_moe = Glm53FlashLocalMoE(mlp, max_rows=MAX_VERIFY_TOKENS)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.local_moe.borrowed

    def forward(self, capture, hidden: torch.Tensor, tp_sum, *, allow_direct=True) -> torch.Tensor:
        del capture
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

        with moe_output_buffer_ctx(None):
            return tp_sum(self.local_moe(hidden, allow_direct=allow_direct))


class Glm53FlashDecoderLayer:
    """Per-layer DecoderLayer combining mHC + (KDA | MLA) + (DenseMLP | MoE)."""

    def __init__(self, layer, *, layer_id: int):
        self.layer_id = layer_id
        self.is_linear_attn = bool(getattr(layer, "is_linear_attn", False))
        self.is_sparse_mlp = bool(getattr(layer, "is_layer_sparse", True))
        self.mhc = Glm53FlashMhc(layer, layer_id=layer_id, is_sparse_mlp=self.is_sparse_mlp)
        self.attention = Glm53FlashKDA(layer.self_attn, layer_id=layer_id) if self.is_linear_attn else Glm53FlashMLA(layer.self_attn, layer_id=layer_id)
        self.mlp = Glm53FlashMoE(layer.mlp, layer_id=layer_id) if self.is_sparse_mlp else Glm53FlashDenseMLP(layer.mlp, layer_id=layer_id)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (*self.mhc.borrowed_tensors, *self.attention.borrowed_tensors, *self.mlp.borrowed_tensors)


class Glm53FlashMegaModel:
    """45-layer Target MegaModel captured and replayed directly by ``Glm53FlashVerifyGraphStrategy``."""

    def __init__(
        self, *, layers: tuple[Glm53FlashDecoderLayer, ...], final_norm_weight: torch.Tensor,
        final_norm_eps: float, final_norm_bias: torch.Tensor | None, lm_head_weight: torch.Tensor,
        tp_sum, tp_size: int, tp_group_name: str | None, decode_mode: bool = False, vocab_shard=None,
    ):
        self.layers, self.final_norm_weight, self.final_norm_eps, self.final_norm_bias = layers, final_norm_weight, final_norm_eps, final_norm_bias
        self.lm_head_weight, self.tp_sum, self.tp_size, self.tp_group_name = lm_head_weight, tp_sum, tp_size, tp_group_name
        self.decode_mode, self.vocab_shard = decode_mode, vocab_shard
        seen, borrowed = set(), []
        for tensor in (*(t for layer in layers for t in layer.borrowed_tensors), final_norm_weight, final_norm_bias, lm_head_weight):
            if isinstance(tensor, torch.Tensor) and id(tensor) not in seen:
                seen.add(id(tensor)); borrowed.append(tensor)
        self.borrowed_tensors = tuple(borrowed)

    @classmethod
    def from_sglang_model(cls, model, *, decode_mode: bool = False) -> Glm53FlashMegaModel:
        inner = getattr(model, "model", None)
        if inner is None or not (raw_layers := getattr(inner, "layers", None)):
            raise ValueError("GLM-5.3-Flash MegaModel requires non-empty model.model.layers")
        decoder_layers = tuple(Glm53FlashDecoderLayer(layer, layer_id=int(getattr(layer, "layer_id", idx))) for idx, layer in enumerate(raw_layers))
        from .glm53_flash_bridge import target_head_weight

        final_norm, lm_head_weight = inner.norm, target_head_weight(model)

        from sglang.srt.runtime_context import get_parallel

        from .glm53_flash_session import flash_tp_device_group
        from .glm53_flash_session import tp_sum as functional_tp_sum
        from .glm53_flash_target_graph import build_verify_vocab_shard

        parallel = get_parallel()
        tp_group = parallel.tp_group
        tp_size = int(tp_group.world_size)
        tp_group_name = None if tp_size <= 1 else flash_tp_device_group(tp_group).group_name
        tp_sum_fn = (lambda v: v) if tp_size <= 1 else partial(functional_tp_sum, group_name=tp_group_name)
        vocab_shard = None if decode_mode else build_verify_vocab_shard(model)
        return cls(
            layers=decoder_layers, final_norm_weight=final_norm.weight.detach(), final_norm_eps=float(final_norm.variance_epsilon),
            final_norm_bias=_effective_norm_bias(final_norm), lm_head_weight=lm_head_weight,
            tp_sum=tp_sum_fn, tp_size=tp_size, tp_group_name=tp_group_name, decode_mode=decode_mode, vocab_shard=vocab_shard,
        )

    def _embed(self, capture, bindings, input_ids: torch.Tensor) -> torch.Tensor:
        if (embedding := bindings.embedding) is None:
            raise RuntimeError("GLM-5.3-Flash MegaModel requires bindings.embedding")
        return embedding(input_ids)

    def supports_vocab_shard(self) -> bool:
        return not self.decode_mode and self.vocab_shard is not None and self.tp_size > 1

    def _lm_head(self, capture, bindings, final_hidden: torch.Tensor, *, use_vocab_shard: bool = False):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        from .glm53_flash_target_graph import pack_vocab_shards, vocab_gather

        del bindings
        retain_hidden = None if self.decode_mode else final_hidden
        if retain_hidden is not None and hasattr(capture, "retain_output"):
            capture.retain_output(retain_hidden)
        local_logits = F.linear(final_hidden, self.lm_head_weight)
        if use_vocab_shard and self.supports_vocab_shard():
            return LogitsProcessorOutput(
                next_token_logits=local_logits,
                next_token_logits_vocab_shard=self.vocab_shard,
                hidden_states=retain_hidden,
            )
        full_logits = pack_vocab_shards(local_logits, vocab_gather(local_logits, size=self.tp_size, group_name=self.tp_group_name), self.tp_size) if (self.tp_size > 1 and self.tp_group_name is not None) else local_logits
        full_logits_fp32 = cast_tensor(full_logits, torch.float32)
        return LogitsProcessorOutput(next_token_logits=full_logits_fp32, hidden_states=retain_hidden)

    def forward(self, bindings, *, use_vocab_shard: bool = False):
        """Run the complete 45-layer forward pass inside an active Blade capture."""
        from bladert.graph.capture import UnsupportedNativeCapture, current_capture, layer_scope

        if (capture := current_capture()) is None:
            raise UnsupportedNativeCapture("GLM-5.3-Flash MegaModel forward requires an active Blade capture")
        with layer_scope("embed"):
            hidden = self._embed(capture, bindings, bindings._runner_slot("input_ids"))
        residual = Glm53FlashMhc.expand_streams(hidden)
        with layer_scope(f"layer_{self.layers[0].layer_id}"):
            attn_in, h_res_a, h_post_a = self.layers[0].mhc.attn_pre(capture, residual)
        last_idx = len(self.layers) - 1
        allow_direct_route = self.decode_mode or bindings.batch_size <= 8
        for idx, layer in enumerate(self.layers):
            with layer_scope(f"layer_{layer.layer_id}"):
                attn_out = layer.attention.forward(capture, attn_in, bindings, self.tp_sum)
                ffn_in, residual, h_res_f, h_post_f, dense_pre_quant = layer.mhc.attn_post_to_ffn_pre(
                    capture, attn_out, residual, h_res_a, h_post_a, allow_dense_mxfp8=not layer.is_sparse_mlp,
                )
                if layer.is_sparse_mlp:
                    ffn_out = layer.mlp.forward(
                        capture, ffn_in, self.tp_sum, allow_direct=allow_direct_route,
                    )
                else:
                    ffn_out = layer.mlp.forward(capture, ffn_in, self.tp_sum, pre_quant=dense_pre_quant)
                if idx < last_idx:
                    attn_in, residual, h_res_a, h_post_a = layer.mhc.ffn_post_to_next_attn_pre(capture, ffn_out, residual, h_res_f, h_post_f, self.layers[idx + 1].mhc)
                else:
                    residual = layer.mhc.apply_post(capture, ffn_out, residual, h_res_f, h_post_f)
        with layer_scope("final_norm"):
            final_hidden = _rms_norm(Glm53FlashMhc.contract_streams(residual), self.final_norm_weight, self.final_norm_eps, bias=self.final_norm_bias)
        with layer_scope("lm_head"):
            return self._lm_head(capture, bindings, final_hidden, use_vocab_shard=use_vocab_shard)
