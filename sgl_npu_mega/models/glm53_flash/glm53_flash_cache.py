"""GLM-5.3-Flash cache storage guards and KDA metadata plans for Decode and Verify."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from sgl_npu_mega.integration.tensor_bind import AddressChangedError


def tensor_layout_meta(tensor: torch.Tensor | None):
    """Include strides and device for contracts that bind an exact tensor view."""
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def cast_tensor(x, dtype):
    """Use the shared NPU Cast ABI: one dimension for IDs, two for activations."""
    if x.dtype == dtype:
        return x
    if x.device.type != "npu":
        return x.to(dtype)
    import torch_npu

    ids = x.dtype in (torch.int32, torch.int64)
    if x.ndim == (1 if ids else 2):
        return torch_npu.npu_dtype_cast(x, dtype)
    operand = x.view(-1) if ids else x.view(-1, x.shape[-1])
    return torch_npu.npu_dtype_cast(operand, dtype).view(x.shape)


def mask_glm53_flash_kda(output, invalid, zero):
    return torch.where(invalid[:, None], zero, output.flatten(1)).view_as(output)


_STORAGE_CHANGED = "GLM-5.3-Flash KV/KPool/KDA storage changed, rebuild graph"
_UNBOUND = object()


def validate_kv(pool, layer):
    kv, _ = pool.get_kv_buffer(layer)
    if (
        not isinstance(kv, torch.Tensor) or kv.dtype != torch.bfloat16 or not kv.numel()
        or not kv.is_contiguous() or kv.ndim != 4 or kv.shape[2:] != (1, 512)
        or kv.shape[1] not in (128, 512)
    ):
        raise ValueError(f"layer {layer} requires contiguous paged BF16 MLA KV")
    return kv


def _kpool_buffers(pool, layer, expected=_UNBOUND):
    route = pool.layer_router.read(layer)
    view, idx = route.view, route.view_layer_id
    if expected is not _UNBOUND and idx != expected:
        raise AddressChangedError(_STORAGE_CHANGED)
    if idx not in view.indexer_layer_id_to_slot or not view.kpool_use_compress:
        if expected is _UNBOUND:
            raise ValueError(f"layer {layer} requires compressed KPool")
        raise AddressChangedError(_STORAGE_CHANGED)
    tails = view.get_compress_tail_buffers(idx)
    if expected is not _UNBOUND and len(tails) != 2:
        raise AddressChangedError(_STORAGE_CHANGED)
    return idx, view.get_index_k_buffer(idx), *tails


def validate_target_pool(pool, layer_ids):
    """Return validated KV and KPool tensors in model layer order for binding."""
    if not layer_ids or set(getattr(pool, "full_attention_layer_id_mapping", None) or ()) != set(layer_ids):
        raise ValueError("incomplete Target KV layer mapping")
    buffers = []
    for layer in layer_ids:
        kv = validate_kv(pool, layer)
        _, index, key, score = _kpool_buffers(pool, layer)
        if key.ndim != 3 or key.shape != score.shape or any(
            not t.numel() or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.shape[-1] != 128
            for t in (index, key, score)
        ):
            raise ValueError(f"layer {layer} requires contiguous BF16 KPool buffers with head_dim=128")
        buffers.append((kv, index, key, score))
    return buffers


def _spec(t):
    return (t, *tensor_layout_meta(t))


def _spec_matches(t, spec) -> bool:
    c, p, s, st, dt, dv = spec
    return (t is c or isinstance(t, torch.Tensor)) and t.data_ptr() == p and t.shape == s and t.stride() == st and t.dtype == dt and t.device == dv


def _require_specs(*pairs) -> None:
    for t, spec in pairs:
        if spec is not None and not _spec_matches(t, spec):
            raise AddressChangedError(_STORAGE_CHANGED)


class _KVBuffers:
    """Bind a physical KV view to its backing tensor once, without bypassing load-back waits."""

    def __init__(self, pool):
        self.inner = getattr(pool, "full_kv_pool", None)
        self.owner = kv = self.inner if self.inner is not None else pool
        self.buffers = getattr(kv, "k_buffer", None)
        self.compressed = getattr(kv, "kpool_use_compress", None)
        self.pps = getattr(kv, "physical_page_size", None)
        self.dtype = getattr(kv, "store_dtype", None)
        self.start = getattr(kv, "start_layer", None)

    def matches(self, pool):
        kv = self.owner
        return (
            getattr(pool, "full_kv_pool", None) is self.inner
            and getattr(pool, "layer_transfer_counter", None) is None
            and getattr(kv, "layer_transfer_counter", None) is None
            and getattr(kv, "k_buffer", None) is self.buffers
            and getattr(kv, "kpool_use_compress", None) is self.compressed
            and (not self.compressed or getattr(kv, "physical_page_size", None) == self.pps)
            and getattr(kv, "store_dtype", None) == self.dtype == getattr(kv, "dtype", None)
            and getattr(kv, "start_layer", None) == self.start
            and callable(getattr(kv, "_kv_local_offset", None))
        )

    def bind(self, pool, layer, spec):
        if not isinstance(self.buffers, (list, tuple)) or not isinstance(self.compressed, bool) or self.dtype is None:
            return None
        if self.inner is not None:
            mapping = getattr(pool, "full_attention_layer_id_mapping", None)
            if not isinstance(mapping, dict) or layer not in mapping:
                return None
            layer = mapping[layer]
        off = self.owner._kv_local_offset(layer)
        if not isinstance(off, int) or not 0 <= off < len(self.buffers):
            return None
        raw = self.buffers[off]
        if not isinstance(raw, torch.Tensor) or raw.dtype != self.dtype:
            return None
        physical = raw
        if self.compressed:
            shape = spec[2]
            if (
                not isinstance(self.pps, int) or self.pps <= 0 or raw.ndim != 4 or not raw.is_contiguous()
                or len(shape) != 4 or shape[1] != self.pps or raw.shape[2:] != shape[2:]
                or raw.shape[0] * raw.shape[1] != shape[0] * self.pps
            ):
                return None
            # Only at bind time: prove the getter's exact strides, including singleton axes.
            physical = raw.view(shape)
        return (layer, off, _spec(raw)) if _spec_matches(physical, spec) else None


class TargetCacheGuard:
    """Views can be recreated by getters. Compare their layouts with minimal per-step overhead."""

    def __init__(self, full, linear, *, decode):
        self.full, self.linear = full, linear
        self.pool, self.requests = full.token_to_kv_pool, linear.req_to_token_pool
        full_map, mamba_map = self.pool.full_attention_layer_id_mapping, self.requests.mamba_map
        self._n_full, self._n_mamba = len(full_map), len(mamba_map)
        full_entries = []
        for layer in full_map:
            idx, index, key, score = _kpool_buffers(self.pool, layer)
            full_entries.append((layer, _spec(self.pool.get_kv_buffer(layer)[0]), idx, _spec(index), _spec(key), _spec(score)))
        lin_entries = []
        for layer in mamba_map:
            state = linear.state_layer_cache(layer)
            if len(state.conv) != 1:
                raise ValueError(f"layer {layer} requires one KDA convolution state")
            lin_entries.append((layer, _spec(state.conv[0]), _spec(state.temporal), None if decode else _spec(state.intermediate_ssm)))
        self._full_entries, self._lin_entries = tuple(full_entries), tuple(lin_entries)
        self._fast_full = self._build_fast_full(self.pool, full_entries)
        self._fast_lin = self._build_fast_lin(linear, lin_entries, decode=decode)

    @staticmethod
    def _build_fast_full(pool, full_entries):
        kv = _KVBuffers(pool)
        mapping, router = pool.full_attention_layer_id_mapping, pool.layer_router
        if not full_entries or not kv.compressed or not kv.matches(pool) or not isinstance(mapping, dict):
            return None
        layers = getattr(router, "_layers", None)
        if not isinstance(layers, dict) or len(layers) != len(full_entries):
            layers = None
        views = {}
        for layer, kv_spec, exp_idx, idx_spec, key_spec, score_spec in full_entries:
            binding = kv.bind(pool, layer, kv_spec)
            if binding is None:
                return None
            route = router.read(layer)
            if layers is not None and layers.get(layer) is not route:
                layers = None
            view, idx = route.view, route.view_layer_id
            slot_map = getattr(view, "indexer_layer_id_to_slot", None)
            idx_buf, tail_k, tail_s = getattr(view, "index_k_buffer", None), getattr(view, "_compress_tail_k", None), getattr(view, "_compress_tail_score", None)
            start_layer = getattr(view, "start_layer", None)
            if (
                idx != exp_idx or getattr(view, "layer_transfer_counter", None) is not None
                or not view.kpool_use_compress or getattr(view, "store_dtype", None) is None
                or view.store_dtype != getattr(view, "dtype", None)
                or not isinstance(slot_map, dict) or idx not in slot_map or not isinstance(start_layer, int)
                or not all(isinstance(b, (list, tuple)) for b in (idx_buf, tail_k, tail_s))
            ):
                return None
            slot, tail_idx = slot_map[idx], idx - start_layer
            if (
                not (0 <= slot < len(idx_buf) and 0 <= tail_idx < len(tail_k) and 0 <= tail_idx < len(tail_s))
                or not _spec_matches(idx_buf[slot], idx_spec) or not _spec_matches(tail_k[tail_idx], key_spec)
                or not _spec_matches(tail_s[tail_idx], score_spec)
            ):
                return None
            group = views.setdefault(id(view), (view, start_layer, view.store_dtype, idx_buf, tail_k, tail_s, []))
            group[-1].append((layer, route, idx, *binding, slot, tail_idx, idx_spec, key_spec, score_spec))
        return kv, mapping.copy(), router, layers, tuple(views.values())

    @staticmethod
    def _build_fast_lin(linear, lin_entries, *, decode: bool):
        if not lin_entries or not hasattr(linear, "state_layer") or not hasattr(linear, "token_to_kv_pool"):
            return None
        lin_pool = linear.token_to_kv_pool
        route = linear.state_layer(lin_entries[0][0])
        shared_view = route.view
        mc = getattr(shared_view, "mamba_cache", None)
        convs = getattr(mc, "conv", None)
        if not isinstance(convs, (list, tuple)) or len(convs) != 1:
            return None
        roots = (convs[0], getattr(mc, "temporal", None))
        if not decode:
            roots += (getattr(mc, "intermediate_ssm", None),)
        if not all(isinstance(t, torch.Tensor) for t in roots):
            return None
        pairs = []
        for layer, *specs in lin_entries:
            if pairs:
                route = linear.state_layer(layer)
            idx = route.view_layer_id
            if route.view is not shared_view or any(not 0 <= idx < t.shape[0] or t[idx].data_ptr() != spec[1] for t, spec in zip(roots, specs)):
                return None
            pairs.append((layer, idx))
        route_pairs = tuple(pairs)
        mamba_map = getattr(linear.req_to_token_pool, "mamba_map", None)
        lr = getattr(lin_pool, "layer_router", None)
        pl = getattr(lr, "_part_layers", None)
        ps = dict(pl) if isinstance(pl, dict) and len(pl) >= len(route_pairs) and not getattr(lr, "_parts_load_layer_wise", False) else None
        specs = tuple(_spec(t) for t in roots) + ((None,) if decode else ())
        return (lin_pool, shared_view, mc, *specs, route_pairs, dict(mamba_map) if isinstance(mamba_map, dict) else None, lr, pl, ps)

    def _verify_fast_full(self, pool, full_map) -> bool:
        if self._fast_full is None:
            return False
        kv, map_snap, router, layers, views = self._fast_full
        if (
            not kv.matches(pool) or not isinstance(full_map, dict) or full_map != map_snap
            or pool.layer_router is not router or getattr(router, "_pool", pool) is not pool
            or (layers is not None and (getattr(router, "_layers", None) is not layers or len(layers) != len(map_snap)))
        ):
            return False
        kv_off, k_buf = kv.owner._kv_local_offset, kv.buffers
        for view, start, dtype, idx_buf, tail_k, tail_s, items in views:
            slots = getattr(view, "indexer_layer_id_to_slot", None)
            if (
                not isinstance(slots, dict) or getattr(view, "layer_transfer_counter", None) is not None
                or not getattr(view, "kpool_use_compress", False) or getattr(view, "start_layer", None) != start
                or getattr(view, "store_dtype", None) != dtype or getattr(view, "dtype", None) != dtype
                or getattr(view, "index_k_buffer", None) is not idx_buf
                or getattr(view, "_compress_tail_k", None) is not tail_k or getattr(view, "_compress_tail_score", None) is not tail_s
            ):
                return False
            for layer, original, idx, kv_layer, off, k_spec, slot, tail_idx, idx_spec, key_spec, score_spec in items:
                # Check route identity and fields, including in-place changes that a shallow dict copy misses.
                route = layers.get(layer) if layers is not None else router.read(layer)
                if (
                    (layers is not None and route is not original) or route.view is not view or route.view_layer_id != idx
                    or kv_off(kv_layer) != off or slots.get(idx) != slot or off >= len(k_buf)
                    or slot >= len(idx_buf) or tail_idx >= len(tail_k) or tail_idx >= len(tail_s)
                ):
                    return False
                _require_specs((k_buf[off], k_spec), (idx_buf[slot], idx_spec), (tail_k[tail_idx], key_spec), (tail_s[tail_idx], score_spec))
        return True

    def _verify_fast_lin(self, linear, mamba_map) -> bool:
        if self._fast_lin is None:
            return False
        lin_pool, exp_view, exp_mc, conv_spec, temp_spec, inter_spec, route_pairs, map_snap, lr, pl, ps = self._fast_lin
        if linear.token_to_kv_pool is not lin_pool:
            return False
        if not (
            map_snap is not None and isinstance(mamba_map, dict) and mamba_map == map_snap
            and ps is not None and getattr(lin_pool, "layer_router", None) is lr
            and getattr(lin_pool, "layer_transfer_counter", None) is None
            and not getattr(lr, "_parts_load_layer_wise", False) and getattr(lr, "_part_layers", None) is pl and pl == ps
        ):
            for layer, exp_idx in route_pairs:
                if layer not in mamba_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                route = linear.state_layer(layer)
                if route.view is not exp_view or route.view_layer_id != exp_idx:
                    return False
        mc = exp_view.mamba_cache
        if mc is not exp_mc or len(mc.conv) != 1:
            return False
        _require_specs((mc.conv[0], conv_spec), (mc.temporal, temp_spec), (mc.intermediate_ssm if inter_spec is not None else None, inter_spec))
        return True

    def verify(self, backend):
        full, linear = getattr(backend, "full_attn_backend", None), getattr(backend, "linear_attn_backend", None)
        if full is not self.full or linear is not self.linear:
            raise AddressChangedError("GLM-5.3-Flash Target attention backend changed, rebuild graph")
        pool, requests = self.pool, self.requests
        if full.token_to_kv_pool is not pool or linear.req_to_token_pool is not requests:
            raise AddressChangedError("GLM-5.3-Flash Target cache pool changed, rebuild graph")
        full_map, mamba_map = pool.full_attention_layer_id_mapping, requests.mamba_map
        if len(full_map) != self._n_full or len(mamba_map) != self._n_mamba:
            raise AddressChangedError(_STORAGE_CHANGED)
        if not self._verify_fast_full(pool, full_map):
            for layer, kv, exp_idx, index, key, score in self._full_entries:
                if layer not in full_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                _require_specs((pool.get_kv_buffer(layer)[0], kv))
                _, live_index, live_key, live_score = _kpool_buffers(pool, layer, expected=exp_idx)
                _require_specs((live_index, index), (live_key, key), (live_score, score))
        if not self._verify_fast_lin(linear, mamba_map):
            for layer, conv, temporal, inter in self._lin_entries:
                if layer not in mamba_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                st = linear.state_layer_cache(layer)
                if len(st.conv) != 1:
                    raise AddressChangedError(_STORAGE_CHANGED)
                _require_specs((st.conv[0], conv), (st.temporal, temporal), (st.intermediate_ssm if inter is not None else None, inter))


class DraftCacheGuard:
    def __init__(self, pool, layer, latent):
        self.pool, self.layer, self.layout = pool, layer, tensor_layout_meta(latent)
        self.page_size = latent.shape[1]
        self._kv = _KVBuffers(pool)
        self._binding = self._kv.bind(pool, layer, _spec(latent)) if self._kv.matches(pool) else None

    def verify(self, pool):
        kv = self._kv
        if pool is self.pool and self._binding is not None and kv.matches(pool):
            layer, off, spec = self._binding
            if (
                (kv.inner is None or pool.full_attention_layer_id_mapping.get(self.layer) == layer)
                and kv.owner._kv_local_offset(layer) == off and off < len(kv.buffers)
                and _spec_matches(kv.buffers[off], spec)
            ):
                return
        if pool is not self.pool or self.layout != tensor_layout_meta(pool.get_kv_buffer(self.layer)[0]):
            raise AddressChangedError("GLM-5.3-Flash Draft KV pool or storage changed, rebuild graph")


class KdaVerifyMetadata(NamedTuple):
    query_start: torch.Tensor
    accepted: torch.Tensor
    conv_slots: torch.Tensor
    valid: torch.Tensor
    invalid: torch.Tensor | None
    lengths: torch.Tensor
    bounds: torch.Tensor | None
    source: torch.Tensor | None
    dest: torch.Tensor | None
    indices: torch.Tensor
    token_order: torch.Tensor
    inverse_order: torch.Tensor


class KdaVerifyMetadataPlan:
    """Unified KDA entry metadata plan supporting both Verify (width>1) and non-MTP Decode (width=1)."""

    def __init__(self, template, batch_size, width, working_slots, scratch_slots, *, decode_mode: bool = False):
        if not decode_mode and scratch_slots < batch_size:
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires at least one scratch slot per batch row")
        self.width = width
        self.working_slots = working_slots
        self.scratch_slots = scratch_slots
        self.decode_mode = decode_mode
        dev = template.device
        self.query_start = torch.arange(batch_size + 1, dtype=torch.int64, device=dev) * width
        self.accepted = torch.full((batch_size,), width, dtype=torch.int32, device=dev)
        self.prefix_zero = torch.zeros(1, dtype=torch.int32, device=dev)
        self.offsets = torch.arange(width, device=dev, dtype=torch.int32)
        self.rows = torch.arange(batch_size, device=dev)
        self.bounds_range = torch.arange(1, batch_size + 1, device=dev, dtype=torch.int32)
        self.token_order = self.rows if decode_mode else torch.arange(batch_size * width, device=dev, dtype=torch.int64)
        self.inverse_order = self.rows
        dest_slots = working_slots if decode_mode else scratch_slots
        self.slot_candidates = torch.arange(min(batch_size, dest_slots), device=dev, dtype=torch.int64)

    def _valid_rows(self, working, scratch, query):
        valid = (working >= 0) & (working < self.working_slots)
        if query is not None:
            valid = valid & (query[:1] == 0) & (query[1:] - query[:-1] == self.width)
        if not self.decode_mode:
            valid = valid & (scratch >= 0) & (scratch < self.scratch_slots)
        return valid

    def refresh_single(self, out, working, scratch, query):
        # A single request naturally satisfies SDK ordering; refresh all metadata slots in place.
        valid = self._valid_rows(working, scratch, query)
        out.valid.copy_(valid)
        torch.logical_not(valid, out=out.invalid)
        working_i64 = working.long()
        if self.decode_mode:
            out.indices.copy_(working_i64.clamp(0, self.working_slots - 1))
        else:
            torch.clamp(working_i64, 0, self.working_slots - 1, out=out.source)
            torch.clamp(scratch.long(), 0, self.scratch_slots - 1, out=out.dest)
            out.dest.mul_(self.width)
            torch.add(self.offsets, out.dest.int(), out=out.indices)
        out.conv_slots.copy_(working_i64)
        out.conv_slots.masked_fill_(out.invalid, -1)
        torch.mul(valid.int(), self.width, out=out.lengths)
        out.bounds[1:].copy_(out.lengths)

    def __call__(self, working, scratch, query, *, prefix_bounds=True):
        valid = self._valid_rows(working, scratch, query)
        order, inverse = self.token_order, self.inverse_order
        if self.decode_mode and self.rows.numel() > 1:
            # RecurrentKda accepts only a valid prefix. Pack all live requests on
            # device and undo this permutation before the next residual update.
            order = torch.argsort(torch.where(valid, self.rows, self.rows + self.rows.numel()))
            inverse = torch.argsort(order)
            working = working.index_select(0, order)
            valid = valid.index_select(0, order)
        conv_slots = torch.where(valid, working, -1).to(torch.int64)
        active_end = torch.where(valid, self.rows + 1, 0).max()
        run_rows = self.rows < active_end
        lengths = torch.where(run_rows, self.width, 0).to(torch.int32)
        bounds = (
            torch.cat((self.prefix_zero, torch.minimum(self.bounds_range, active_end.to(torch.int32)) * self.width))
            if prefix_bounds else None
        )
        if self.decode_mode:
            source = dest = None
            indices = working.clamp(0, self.working_slots - 1).to(torch.int32)
        else:
            source = torch.where(valid, working.clamp(0, self.working_slots - 1), 0).long()
            cand = self.slot_candidates
            scratch_i64 = scratch.long()
            used = ((cand[:, None] == scratch_i64[None, :]) & valid[None, :]).any(dim=1)
            # With at least batch_size candidates, any invalid row leaves a free slot.
            safe_slot = torch.where(used, self.scratch_slots, cand).min().clamp(max=self.scratch_slots - 1)
            dest_slot = torch.where(valid, scratch_i64.clamp(0, self.scratch_slots - 1), safe_slot)
            start = dest_slot * self.width
            dest, indices = start.long(), (start[:, None].int() + self.offsets).flatten()
        return KdaVerifyMetadata(
            self.query_start, self.accepted, conv_slots, valid, (~valid if prefix_bounds else None),
            lengths, bounds, source, dest, indices, order, inverse,
        )


def KdaDecodeMetadataPlan(template, batch_size, working_slots):
    """KDA metadata plan for non-MTP Decode (width=1), reusing the unified implementation."""
    return KdaVerifyMetadataPlan(template, batch_size, 1, working_slots, working_slots, decode_mode=True)


def _detach_layer_view(tensor: torch.Tensor) -> torch.Tensor:
    """Detach ``_base`` view chains on multi-layer pools while preserving zero-copy offsets and tensor identity."""
    return tensor.detach() if getattr(tensor, "_base", None) is not None else tensor


def _validate_kda_base_cache(cache, role: str):
    if getattr(cache, "replayssm_rawv", None) is not None or len(cache.conv) != 1:
        raise ValueError(f"GLM-5.3-Flash Ascend {role} requires native KDA conv and SSM state")
    conv, temporal = cache.conv[0], cache.temporal
    if (
        conv.ndim != 3 or not conv.shape[0] or conv.dtype != torch.bfloat16
        or temporal.ndim != 4 or temporal.dtype != torch.float32
        or conv.shape[0] != temporal.shape[0] or temporal.shape[-1] != temporal.shape[-2]
        or conv.shape[-1] != 3 * temporal.shape[1] * temporal.shape[2] or temporal.device != conv.device
    ):
        raise ValueError(f"GLM-5.3-Flash Ascend {role} KDA cache geometry is unsupported")
    return conv, temporal


@dataclass(frozen=True)
class AscendVerifyKDALayer:
    """Bind Verify-mode conv history, FP32 recurrent states, and speculative draft scratch buffers."""

    conv: torch.Tensor
    temporal: torch.Tensor
    temporal_scratch: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        scratch = getattr(cache, "intermediate_ssm", None)
        if scratch is None:
            raise ValueError("GLM-5.3-Flash Ascend Verify requires full SSM scratch")
        conv, temporal = _validate_kda_base_cache(cache, "Verify")
        if (
            scratch.ndim != 5 or scratch.shape[2:] != temporal.shape[1:]
            or not scratch.shape[0] or not scratch.shape[1] or conv.shape[1] != scratch.shape[1] + 2
            or scratch.dtype != temporal.dtype or scratch.device != conv.device
        ):
            raise ValueError("GLM-5.3-Flash Ascend Verify cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal), _detach_layer_view(scratch))


@dataclass(frozen=True)
class AscendDecodeKDALayer:
    """Bind non-MTP Decode conv history and FP32 recurrent state pools (no scratch buffer)."""

    conv: torch.Tensor
    temporal: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        conv, temporal = _validate_kda_base_cache(cache, "Decode")
        if conv.shape[1] < 3:
            raise ValueError("GLM-5.3-Flash Ascend Decode KDA cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal))


def _causal_update(x, weight, conv_states, query_start, cache_indices, accepted):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        from .glm53_flash_ops import record_glm53_flash_causal_conv

        return record_glm53_flash_causal_conv(capture, x, weight, conv_states, query_start, cache_indices, accepted)

    from sgl_kernel_npu.operators.mamba import causal_conv1d

    return causal_conv1d(
        x, weight, conv_states=conv_states, query_start_loc=query_start, cache_indices=cache_indices,
        num_accepted_tokens=accepted, activation_mode=1, pad_slot_id=-1, run_mode=1,
    )
