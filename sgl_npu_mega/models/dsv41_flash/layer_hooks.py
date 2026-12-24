# SPDX-License-Identifier: Apache-2.0
"""Runtime capture-time hooks wiring DSv4.1-Flash 2-SuperKernel architecture into SGLang.

Patches ``NonCudaDecoderMixin.forward_hc_pre_from_prev`` (Target) and
``NonCudaDSparkMixin._forward_hc_pre_from_prev`` (DSpark Draft) ONLY during BladeRT
``capture_one()`` recording, restoring original methods in ``finally:``.
Zero edits to SGLang source and zero mutation of host weight storage.
"""

from __future__ import annotations

import logging
import os
import weakref
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist

from sgl_npu_mega.operators.ascendc.dsv41_attn_pre_sk import (
    record_dsv41_attn_pre_sk,
)
from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import (
    pack_mxfp8_scale_l0b,
    pack_w4a8_moe_scales,
    record_dsv41_moe_layer_sk,
)

logger = logging.getLogger(__name__)

_LAYER_PACK_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_ATTN_PACK_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_P2P_PEERS_CACHE: dict[tuple[int, int], torch.Tensor | None] = {}


def _get_dsv41_moe_peer_ptrs(device: torch.device) -> tuple[torch.Tensor | None, int, int]:
    """Return (peer_ptrs[8] int64 NPU tensor, world_size, rank) for fused 1-RTT P2P AR."""
    if not dist.is_initialized():
        return torch.zeros((8,), dtype=torch.int64, device=device), 1, 0

    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    world = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    if world <= 1:
        return torch.zeros((8,), dtype=torch.int64, device=device), 1, 0

    key = (id(tp_group), int(device.index or 0))
    if key in _P2P_PEERS_CACHE:
        return _P2P_PEERS_CACHE[key], world, rank

    peer_tensor: torch.Tensor | None = None
    try:
        from sgl_npu_mega.operators.collectives.provider import NativeCollectives

        provider = NativeCollectives.create(tp_group.device_group)
        if provider is not None:
            if not hasattr(provider, "_dsv41_moe_p2p_state"):
                setattr(provider, "_dsv41_moe_p2p_state", None)
            state = provider._init_p2p_channel(
                tp_group.device_group,
                state_attr="_dsv41_moe_p2p_state",
                artifact_resolver=lambda: provider._root / "p2p_allreduce_bfloat16.bin",
                entry="mk_p2p_allreduce_bfloat16",
                buffer_bytes=6 * 1024 * 1024,
                label="DSv41 MoE P2P",
            )
            if state is not None and state.get("peer_ptrs"):
                padded = [*state["peer_ptrs"], *([0] * (8 - world))]
                with torch._C._DisableTorchDispatch():
                    peer_tensor = torch.tensor(padded, dtype=torch.int64, device=device)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[sgl_npu_mega][dsv41] Dedicated MoE P2P init failed: %s", exc)
        peer_tensor = None

    _P2P_PEERS_CACHE[key] = peer_tensor
    return peer_tensor, world, rank


def _prepare_moe_sk_weights(layer: Any) -> dict[str, Any] | None:
    """Cache packed L0B_MX scales once per MoE layer; weights stay 100% zero-copy."""
    cached = _LAYER_PACK_CACHE.get(layer)
    if cached is not None:
        return cached if cached else None

    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None)
    gate = getattr(mlp, "gate", None)
    if experts is None or gate is None:
        _LAYER_PACK_CACHE[layer] = {}
        return None

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    w13_sc = getattr(experts, "w13_weight_scale_inv", None)
    if w13_sc is None:
        w13_sc = getattr(experts, "w13_weight_scale", None)
    w2_sc = getattr(experts, "w2_weight_scale_inv", None)
    if w2_sc is None:
        w2_sc = getattr(experts, "w2_weight_scale", None)
    router_w = getattr(gate, "weight", None)
    router_bias = getattr(gate, "e_score_correction_bias", None)
    if any(x is None for x in (w13, w2, w13_sc, w2_sc, router_w, router_bias)):
        _LAYER_PACK_CACHE[layer] = {}
        return None

    try:
        with torch._C._DisableTorchDispatch():
            # w13_sc: [E, K/64, 2*N_half, 2] -> [E, 2*N_half, K/64, 2]
            if w13_sc.dim() != 4 or w2_sc.dim() != 4:
                _LAYER_PACK_CACHE[layer] = {}
                return None
            E = int(w13_sc.shape[0])
            H = int(w13_sc.shape[1]) * 64
            N_half_padded = int(w13_sc.shape[2]) // 2
            K2_pad = int(w2_sc.shape[1]) * 64
            if H != 5120 or N_half_padded % 32 != 0 or K2_pad % 64 != 0:
                _LAYER_PACK_CACHE[layer] = {}
                return None
            orig_shapes = getattr(experts, "_mxfp4_original_shapes", None) or {}
            orig_w13 = orig_shapes.get("w13_weight")
            N_real = (int(orig_w13[1]) // 2) if orig_w13 is not None else N_half_padded
            N_real_groups = N_real // 32
            N_half_groups = N_half_padded // 32

            w13_sc_mx, w2_sc_mx = pack_w4a8_moe_scales(
                w13_sc.transpose(1, 2).contiguous(),
                w2_sc.transpose(1, 2).contiguous(),
                H=H,
                N_real_groups=N_real_groups,
                N_half_groups=N_half_groups,
                K2_pad=K2_pad,
            )

            # Shared experts (MXFP8 row-major weight + packed L0B_MX scale)
            shd = getattr(mlp, "shared_experts", None)
            has_shared = False
            shd_w13 = shd_w13_sc = shd_w2 = shd_w2_sc = None
            if shd is not None:
                gu = getattr(shd, "gate_up_proj", None)
                dn = getattr(shd, "down_proj", None)
                if (
                    gu is not None
                    and dn is not None
                    and getattr(gu, "weight", None) is not None
                    and getattr(dn, "weight", None) is not None
                    and gu.weight.dtype == torch.float8_e4m3fn
                    and dn.weight.dtype == torch.float8_e4m3fn
                ):
                    gu_sc = getattr(gu, "weight_scale", None)
                    if gu_sc is None:
                        gu_sc = getattr(gu, "weight_scale_inv", None)
                    dn_sc = getattr(dn, "weight_scale", None)
                    if dn_sc is None:
                        dn_sc = getattr(dn, "weight_scale_inv", None)
                    if gu_sc is not None and dn_sc is not None:
                        gw = gu.weight
                        dw = dn.weight
                        # Ensure row-major [N, K] for MXFP8 GEMV
                        if gw.shape[0] == H and gw.shape[1] != H:
                            gw = gw.t().contiguous()
                        if dw.shape[1] == H and dw.shape[0] != H:
                            dw = dw.t().contiguous()
                        shd_n_real = int(gw.shape[0]) // 2
                        if dw.shape[1] > shd_n_real:
                            dw = dw[:, :shd_n_real].contiguous()
                        shd_w13 = gw
                        shd_w13_sc = pack_mxfp8_scale_l0b(gu_sc.contiguous())
                        shd_w2 = dw
                        shd_w2_sc = pack_mxfp8_scale_l0b(dn_sc.contiguous())
                        has_shared = True

            if not has_shared:
                dev = w13.device
                shd_w13 = torch.empty((16, H), dtype=torch.float8_e4m3fn, device=dev)
                shd_w13_sc = torch.empty((1, H // 64, 16, 2), dtype=torch.uint8, device=dev)
                shd_w2 = torch.empty((H, 16), dtype=torch.float8_e4m3fn, device=dev)
                shd_w2_sc = torch.empty((H // 16, 1, 16, 2), dtype=torch.uint8, device=dev)

            top_k = int(getattr(mlp, "top_k", None) or getattr(gate, "top_k", 6))
            routed_scale = float(
                getattr(mlp, "routed_scaling_factor", None)
                or getattr(gate, "routed_scaling_factor", 1.5)
            )
            clamp_limit = float(getattr(mlp, "clamp_limit", None) or 10.0)
            info = {
                "E": E,
                "H": H,
                "N_real_groups": N_real_groups,
                "N_half_groups": N_half_groups,
                "K2_pad": K2_pad,
                "top_k": top_k,
                "routed_scaling_factor": routed_scale,
                "clamp_limit": clamp_limit,
                "router_w": router_w.data if hasattr(router_w, "data") else router_w,
                "router_bias": router_bias.data.float()
                if router_bias.dtype != torch.float32
                else router_bias.data,
                "w13_nz": w13,
                "w13_sc_mx": w13_sc_mx,
                "w2_nz": w2,
                "w2_sc_mx": w2_sc_mx,
                "has_shared": has_shared,
                "shd_w13": shd_w13,
                "shd_w13_sc": shd_w13_sc,
                "shd_w2": shd_w2,
                "shd_w2_sc": shd_w2_sc,
            }
            _LAYER_PACK_CACHE[layer] = info
            if getattr(layer, "layer_id", -1) == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                logger.info(
                    "[sgl_npu_mega][dsv41] L0 weights: w13=%s:%s w13_sc=%s w2=%s w2_sc=%s router=%s:%s shd=%s shd_w13=%s shd_w13_sc=%s shd_w2=%s shd_w2_sc=%s",
                    tuple(w13.shape), w13.dtype, tuple(w13_sc.shape),
                    tuple(w2.shape), tuple(w2_sc.shape),
                    tuple(info["router_w"].shape), info["router_w"].dtype,
                    has_shared,
                    tuple(shd_w13.shape), tuple(shd_w13_sc.shape),
                    tuple(shd_w2.shape), tuple(shd_w2_sc.shape),
                )
            return info
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[sgl_npu_mega][dsv41] MoE SK weight prep skipped layer=%s: %s",
            getattr(layer, "layer_id", "?"),
            exc,
        )
        _LAYER_PACK_CACHE[layer] = {}
        return None


def _try_run_moe_sk(
    layer: Any,
    capture: Any,
    residual: torch.Tensor,
    hc_pre: torch.Tensor,
    hc_post: torch.Tensor,
    hc_comb: torch.Tensor,
) -> torch.Tensor | None:
    """Attempt to record mk_dsv41_moe_layer_sk for one layer's FFN+mHC block."""
    if residual.ndim != 3 or residual.shape[1] != 4 or residual.shape[2] != 5120:
        return None
    T = int(residual.shape[0])
    if T <= 0 or T > 16:
        return None

    info = _prepare_moe_sk_weights(layer)
    if info is None:
        return None

    peer_ptrs, world, rank = _get_dsv41_moe_peer_ptrs(residual.device)
    if peer_ptrs is None:
        return None

    norm = getattr(layer, "post_attention_layernorm", None)
    if norm is None or getattr(norm, "weight", None) is None:
        return None
    eps = float(getattr(norm, "variance_epsilon", getattr(layer, "rms_norm_eps", 1e-20)))

    out_hc = record_dsv41_moe_layer_sk(
        capture,
        layer=layer,
        x_hc=residual.reshape(T * 4, 5120).contiguous(),
        hc_pre=hc_pre.float().contiguous(),
        hc_post=hc_post.float().contiguous(),
        hc_comb=hc_comb.float().reshape(T, 16).contiguous(),
        norm_w=norm.weight,
        router_w=info["router_w"],
        router_bias=info["router_bias"],
        shd_w13=info["shd_w13"],
        shd_w13_sc=info["shd_w13_sc"],
        shd_w2=info["shd_w2"],
        shd_w2_sc=info["shd_w2_sc"],
        w13_nz=info["w13_nz"],
        w13_sc_mx=info["w13_sc_mx"],
        w2_nz=info["w2_nz"],
        w2_sc_mx=info["w2_sc_mx"],
        peer_ptrs=peer_ptrs,
        top_k=info["top_k"],
        N_real_groups=info["N_real_groups"],
        N_half_groups=info["N_half_groups"],
        K2_pad=info["K2_pad"],
        clamp_limit=info["clamp_limit"],
        routed_scaling_factor=info["routed_scaling_factor"],
        rms_norm_eps=eps,
        has_hc=True,
        has_shared=info["has_shared"],
        world_size=world,
        rank=rank,
    )
    if out_hc is None:
        return None
    probes = getattr(capture, "_dsv41_probe_outs", None)
    if probes is not None:
        probes.append((residual, out_hc))
    return out_hc.view(T, 4, 5120)


def _prepare_attn_pre_sk_weights(attn: Any) -> dict[str, Any] | None:
    """Cache packed L0B_MX scales for Attention Pre-MLA SuperKernel once per layer."""
    cached = _ATTN_PACK_CACHE.get(attn)
    if cached is not None:
        return cached if cached else None

    try:
        with torch._C._DisableTorchDispatch():
            if getattr(attn, "q_head_norm", False):
                _ATTN_PACK_CACHE[attn] = {}
                return None
            if int(getattr(attn, "q_lora_rank", 0)) != 1280 or int(getattr(attn, "head_dim", 0)) != 512:
                _ATTN_PACK_CACHE[attn] = {}
                return None
            n_heads = int(getattr(attn, "n_local_heads", 0))
            if n_heads != 8:
                _ATTN_PACK_CACHE[attn] = {}
                return None

            q_norm = getattr(attn, "q_norm", None)
            kv_norm = getattr(attn, "kv_norm", None)
            wq_b_mod = getattr(attn, "wq_b", None)
            if any(x is None for x in (q_norm, kv_norm, wq_b_mod)):
                _ATTN_PACK_CACHE[attn] = {}
                return None

            def _get_sc(mod: Any):
                sc = getattr(mod, "weight_scale", None)
                return sc if sc is not None else getattr(mod, "weight_scale_inv", None)

            if getattr(attn, "fuse_wqa_wkv", False):
                wqkv = getattr(attn, "wqkv_a", None)
                if wqkv is None or wqkv.weight.dtype != torch.float8_e4m3fn:
                    _ATTN_PACK_CACHE[attn] = {}
                    return None
                sc = _get_sc(wqkv)
                if sc is None:
                    _ATTN_PACK_CACHE[attn] = {}
                    return None
                w = wqkv.weight
                if w.shape[0] == 5120 and w.shape[1] != 5120:
                    w = w.t().contiguous()
                wq_a = w[:1280].contiguous()
                wkv = w[1280:1792].contiguous()
                if sc.dim() == 3:
                    wq_a_sc = pack_mxfp8_scale_l0b(sc[:, :1280, :].contiguous())
                    wkv_sc = pack_mxfp8_scale_l0b(sc[:, 1280:1792, :].contiguous())
                else:
                    wq_a_sc = pack_mxfp8_scale_l0b(sc[:1280].contiguous())
                    wkv_sc = pack_mxfp8_scale_l0b(sc[1280:1792].contiguous())
            else:
                wq_a_mod = getattr(attn, "wq_a", None)
                wkv_mod = getattr(attn, "wkv", None)
                if (
                    wq_a_mod is None
                    or wkv_mod is None
                    or wq_a_mod.weight.dtype != torch.float8_e4m3fn
                    or wkv_mod.weight.dtype != torch.float8_e4m3fn
                ):
                    _ATTN_PACK_CACHE[attn] = {}
                    return None
                wq_a_sc_raw = _get_sc(wq_a_mod)
                wkv_sc_raw = _get_sc(wkv_mod)
                if wq_a_sc_raw is None or wkv_sc_raw is None:
                    _ATTN_PACK_CACHE[attn] = {}
                    return None
                wq_a = wq_a_mod.weight
                if wq_a.shape[0] == 5120 and wq_a.shape[1] != 5120:
                    wq_a = wq_a.t().contiguous()
                wkv = wkv_mod.weight
                if wkv.shape[0] == 5120 and wkv.shape[1] != 5120:
                    wkv = wkv.t().contiguous()
                wq_a_sc = pack_mxfp8_scale_l0b(wq_a_sc_raw.contiguous())
                wkv_sc = pack_mxfp8_scale_l0b(wkv_sc_raw.contiguous())

            if wq_b_mod.weight.dtype != torch.float8_e4m3fn:
                _ATTN_PACK_CACHE[attn] = {}
                return None
            wq_b_sc_raw = _get_sc(wq_b_mod)
            if wq_b_sc_raw is None:
                _ATTN_PACK_CACHE[attn] = {}
                return None
            wq_b = wq_b_mod.weight
            if wq_b.shape[0] == 1280 and wq_b.shape[1] != 1280:
                wq_b = wq_b.t().contiguous()
            wq_b_sc = pack_mxfp8_scale_l0b(wq_b_sc_raw.contiguous())

            info = {
                "wq_a": wq_a,
                "wq_a_sc": wq_a_sc,
                "wkv": wkv,
                "wkv_sc": wkv_sc,
                "wq_b": wq_b,
                "wq_b_sc": wq_b_sc,
                "qa_norm_w": q_norm.weight,
                "k_norm_w": kv_norm.weight,
                "eps": float(getattr(attn, "eps", getattr(q_norm, "variance_epsilon", 1e-20))),
                "n_heads": n_heads,
            }
            _ATTN_PACK_CACHE[attn] = info
            return info
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[sgl_npu_mega][dsv41] AttnPre SK weight prep skipped layer=%s: %s",
            getattr(attn, "layer_id", "?"),
            exc,
        )
        _ATTN_PACK_CACHE[attn] = {}
        return None


def _try_run_attn_pre_sk(
    attn: Any,
    capture: Any,
    x: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    attn_backend: Any,
    q_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, None] | None:
    """Attempt to record mk_dsv41_attn_pre_sk for MqaAttentionBase._forward_prepare."""
    if x.ndim != 2 or x.shape[1] != 5120 or x.dtype != torch.bfloat16:
        return None
    T = int(x.shape[0])
    if T <= 0 or T > 16:
        return None

    info = _prepare_attn_pre_sk_weights(attn)
    if info is None:
        return None

    # Fetch NPU RoPE cos/sin [T, 64] FP32
    cos4, sin4 = attn._get_npu_rope_position_cache(
        forward_batch, positions, x.dtype, inverse=False
    )
    cos_tab = cos4.reshape(T, 64).float().contiguous()
    sin_tab = sin4.reshape(T, 64).float().contiguous()

    # Reuse unit norm weights when input x is already normed by attn_hc.combine
    ones_w = getattr(attn, "_mk_dsv41_ones_norm_w", None)
    if ones_w is None or ones_w.device != x.device:
        with torch._C._DisableTorchDispatch():
            ones_w = torch.ones((5120,), dtype=torch.bfloat16, device=x.device)
        attn._mk_dsv41_ones_norm_w = ones_w
    hc_pre_dummy = getattr(attn, "_mk_dsv41_hc_pre_dummy", None)
    if hc_pre_dummy is None or hc_pre_dummy.device != x.device or hc_pre_dummy.shape[0] != T:
        with torch._C._DisableTorchDispatch():
            hc_pre_dummy = torch.ones((T, 4), dtype=torch.float32, device=x.device)
        attn._mk_dsv41_hc_pre_dummy = hc_pre_dummy

    # Note: when has_hc=False, x is already RMSNormed; we pass layer's residual+hc_pre
    # when available via _mk_dsv41_pending_hc so Stage 1 does exact HcCollapse+RMSNorm!
    pending_hc = getattr(attn, "_mk_dsv41_pending_hc", None)
    if pending_hc is not None:
        x_hc, hc_pre, in_norm_w, eps = pending_hc
        attn._mk_dsv41_pending_hc = None
        res = record_dsv41_attn_pre_sk(
            capture,
            layer=attn,
            x_hc=x_hc.reshape(T * 4, 5120).contiguous(),
            hc_pre=hc_pre.float().contiguous(),
            in_norm_w=in_norm_w,
            wq_a=info["wq_a"],
            wq_a_sc=info["wq_a_sc"],
            qa_norm_w=info["qa_norm_w"],
            wq_b=info["wq_b"],
            wq_b_sc=info["wq_b_sc"],
            wkv=info["wkv"],
            wkv_sc=info["wkv_sc"],
            k_norm_w=info["k_norm_w"],
            cos_tab=cos_tab,
            sin_tab=sin_tab,
            has_hc=True,
            do_kv=True,
            orig_heads=info["n_heads"],
            target_heads=info["n_heads"],
            rms_norm_eps=eps,
        )
    else:
        return None

    if res is None:
        return None
    q_sk, kv_sk = res
    attn_backend.store_cache(
        layer_id=attn.layer_id,
        swa_k=kv_sk,
        forward_batch=forward_batch,
    )
    if q_out is not None:
        q_out.copy_(q_sk)
    return q_sk, None


@contextmanager
def dsv41_superkernel_hooks(capture: Any, stats: dict | None = None):
    """Temporarily hook DSv4.1 Target & DSpark Attention/FFN blocks to emit 2-SK."""
    enable_moe = os.environ.get("MK_DSV41_MOE_SK", "1") == "1"
    enable_attn_pre = os.environ.get("MK_DSV41_ATTN_PRE_SK", "0") == "1"
    if not enable_moe and not enable_attn_pre:
        yield
        return

    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v4 import MQALayer
    from sglang.srt.models.deepseek_v4_platform_stage import (
        NonCudaDecoderMixin,
        NonCudaDSparkMixin,
    )

    orig_target_fwd = NonCudaDecoderMixin.forward_hc_pre_from_prev
    orig_draft_fwd = NonCudaDSparkMixin._forward_hc_pre_from_prev
    orig_attn_prepare = MQALayer._forward_prepare if enable_attn_pre else None

    def _patched_target_fwd(self, positions, state, input_ids, forward_batch, input_ids_global):
        self._init_boundaries()
        local_boundary, next_boundary = (
            self._extend_boundaries
            if mhc.is_local_extend(forward_batch)
            else (self.local_boundary, self.next_boundary)
        )
        stats_stream = None
        if mhc.use_stats_stream(self.hc_cfg, forward_batch, state.residual):
            stats_stream = self.hc_stats_stream

        # 1. Attention sublayer (unchanged for now; AttnPre SK wires in next)
        assert self.attn_hc is not None
        if self._mega_closed_seam:
            state = mhc.mega_closed_seam(
                hc=self.attn_hc, state=state, extend=local_boundary.extend
            )
        residual = state.residual
        attn_pre_in = state.pre
        quantized = [] if self.self_attn.accepts_mxfp8_swizzled_input() else None
        mhc.fork_stats_stream(stats_stream)
        if enable_attn_pre and attn_pre_in is not None and residual.ndim == 3:
            in_norm = getattr(self, "input_layernorm", None)
            if in_norm is not None and getattr(in_norm, "weight", None) is not None:
                in_eps = float(getattr(in_norm, "variance_epsilon", getattr(self, "rms_norm_eps", 1e-20)))
                self.self_attn._mk_dsv41_pending_hc = (residual, attn_pre_in, in_norm.weight, in_eps)
        x = mhc.combine(self.attn_hc, state, quantized)
        precomputed = state.stats
        state.release()
        del state
        world_size = self.self_attn.attn_tp_size
        fuse_all_reduce_mhc = self._can_fuse_attn_mhc and False
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            y = self.self_attn(
                x=x,
                positions=positions,
                forward_batch=forward_batch,
                x_quant=quantized[0] if quantized else None,
                defer_all_reduce=fuse_all_reduce_mhc,
            )
        del x
        state = mhc.run_attn_post(
            self.attn_hc,
            y,
            residual,
            stats_stream=stats_stream,
            next=local_boundary,
            world_size=world_size,
            precomputed=precomputed,
        )

        # 2. FFN+mHC sublayer -> single 32c MIX mk_dsv41_moe_layer_sk!
        assert self.ffn_hc is not None
        ffn_res = state.residual
        ffn_pre_in = state.pre
        if ffn_pre_in is not None and ffn_res.ndim == 3:
            if state.stats is not None:
                ffn_pre_next, ffn_post, ffn_comb = state.stats
            elif getattr(mhc, "_model_ops", None) is not None:
                _, (ffn_pre_next, ffn_post, ffn_comb) = mhc._model_ops.mhc.pre_with_stats(
                    self.ffn_hc, ffn_res, ffn_pre_in
                )
            else:
                ffn_pre_next, ffn_post, ffn_comb = mhc.mix_stats_from_state(
                    self.ffn_hc, ffn_res, state, None
                )
            out_res = _try_run_moe_sk(
                self, capture, ffn_res, ffn_pre_in, ffn_post, ffn_comb
            )
            if out_res is not None:
                state.release()
                if stats is not None:
                    stats["native"]["mk_dsv41_moe_layer_sk"] += 1
                return mhc.HcState(out_res, ffn_pre_next)

        # Fallback to native SGLang FFN path
        residual = state.residual
        mhc.fork_stats_stream(stats_stream)
        x = mhc.combine(self.ffn_hc, state)
        precomputed = state.stats
        state.release()
        del state
        y = self._run_moe_ffn_dp_sync(
            x,
            forward_batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            return_moe_output=False,
        )
        del x
        return mhc.run_moe_post(
            self.ffn_hc,
            y,
            residual,
            stats_stream=stats_stream,
            next=next_boundary,
            world_size=self.mlp.tp_size,
            precomputed=precomputed,
        )

    def _patched_draft_fwd(self, positions, hidden_states, forward_batch, prev_pre):
        assert self.attn_hc is not None and self.ffn_hc is not None
        stats_stream = None
        if mhc.use_stats_stream(self.hc_cfg, forward_batch, hidden_states):
            stats_stream = self.hc_stats_stream

        residual = hidden_states
        mhc.fork_stats_stream(stats_stream)
        attn_state = mhc.HcState(hidden_states, prev_pre)
        x = mhc.combine(self.attn_hc, attn_state)
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            x = self.self_attn(positions, x, forward_batch)
        attn_pre, attn_post, attn_comb = mhc.mix_stats_from_state(
            self.attn_hc, hidden_states, attn_state, stats_stream
        )
        if stats_stream is not None:
            torch.cuda.current_stream().wait_stream(stats_stream)
        hidden_states = self.hc_post(x, residual, attn_post, attn_comb)

        # Draft FFN+mHC -> single 32c MIX mk_dsv41_moe_layer_sk!
        ffn_state = mhc.HcState(hidden_states, attn_pre)
        if getattr(mhc, "_model_ops", None) is not None and attn_pre is not None:
            _, (ffn_pre, ffn_post, ffn_comb) = mhc._model_ops.mhc.pre_with_stats(
                self.ffn_hc, hidden_states, attn_pre
            )
        else:
            ffn_pre, ffn_post, ffn_comb = mhc.mix_stats_from_state(
                self.ffn_hc, hidden_states, ffn_state, None
            )
        out_res = _try_run_moe_sk(
            self, capture, hidden_states, attn_pre, ffn_post, ffn_comb
        )
        if out_res is not None:
            if stats is not None:
                stats["native"]["mk_dsv41_moe_layer_sk"] += 1
            return out_res, ffn_pre

        x = mhc.combine(self.ffn_hc, ffn_state)
        x = self._run_ffn(x, forward_batch)
        hidden_states = self.hc_post(x, hidden_states, ffn_post, ffn_comb)
        return hidden_states, ffn_pre

    def _patched_attn_prepare(
        self,
        x,
        positions,
        forward_batch,
        attn_backend,
        q_out=None,
        x_quant=None,
        q_rope_out=None,
        k_nope_out=None,
        k_rope_out=None,
    ):
        if enable_attn_pre:
            res = _try_run_attn_pre_sk(
                self, capture, x, positions, forward_batch, attn_backend, q_out=q_out
            )
            if res is not None:
                if stats is not None:
                    stats["native"]["mk_dsv41_attn_pre_sk"] += 1
                return res
        return orig_attn_prepare(
            self,
            x,
            positions,
            forward_batch,
            attn_backend,
            q_out=q_out,
            x_quant=x_quant,
            q_rope_out=q_rope_out,
            k_nope_out=k_nope_out,
            k_rope_out=k_rope_out,
        )

    NonCudaDecoderMixin.forward_hc_pre_from_prev = _patched_target_fwd
    NonCudaDSparkMixin._forward_hc_pre_from_prev = _patched_draft_fwd
    if enable_attn_pre:
        MQALayer._forward_prepare = _patched_attn_prepare
    try:
        yield
    finally:
        NonCudaDecoderMixin.forward_hc_pre_from_prev = orig_target_fwd
        NonCudaDSparkMixin._forward_hc_pre_from_prev = orig_draft_fwd
        if enable_attn_pre and orig_attn_prepare is not None:
            MQALayer._forward_prepare = orig_attn_prepare
