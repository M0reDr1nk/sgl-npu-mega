"""GLM-5.3-Flash compressed KPool read/write plans (Decode & Verify) and PoolKeyIndexer capture ops."""

from functools import partial
from typing import NamedTuple

import torch


class KPoolReadState(NamedTuple):
    ends: torch.Tensor
    lengths: torch.Tensor
    tails: torch.Tensor
    pages: torch.Tensor
    keep_history: torch.Tensor
    replacement: torch.Tensor


def prepare_glm53_flash_kpool_read(positions, ends, lengths, tails, pages, row_ids, columns, *, topk, pool_size, out=None):
    rows = positions.numel()
    valid = (row_ids < ends[-1])[:, None]
    visible = (torch.where(valid[:, 0], positions, 0).long() + 1)[:, None]
    tail_start = (visible // pool_size) * pool_size
    history = tail_start.clamp_max(topk)
    tail_col = columns - history
    keep_tail = valid & (tail_col >= 0) & (tail_col < visible - tail_start)
    if out is not None:
        out.ends[:-1].copy_(ends)
        torch.clamp_min(lengths, 1, out=out.lengths[:-1])
        out.tails[:-1].copy_(tails)
        out.pages[:-1].copy_(pages)
        torch.logical_and(valid, columns < history, out=out.keep_history)
        torch.add((tail_start - history).int(), columns, out=out.replacement)
        out.replacement.masked_fill_(~keep_tail, -1)
        return out
    return KPoolReadState(
        torch.cat((ends, ends.new_full((1,), rows + 1))),
        torch.cat((lengths.clamp_min(1), lengths.new_ones(1))),
        torch.cat((tails, tails.new_zeros(1))),
        torch.cat((pages, pages.new_zeros((1, pages.shape[1])))),
        valid & (columns < history),
        torch.where(keep_tail, tail_start + tail_col, -1).int(),
    )


class KPoolReadBinding:
    """Maintain fixed-address KPool read sentinels, history masks, and causal tails per Verify/Decode bucket."""

    def __init__(self, metadata, positions, *, batch, topk, pool_size):
        self.batch, self.rows, self.topk, self.pool_size = batch, positions.numel(), topk, pool_size
        dev = positions.device
        self.row_ids = torch.arange(self.rows, device=dev)
        self.columns = torch.arange(topk + pool_size - 1, dtype=torch.int32, device=dev)
        self.query_zero = torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev)
        self.weights_zero = torch.zeros((1, 32), dtype=torch.bfloat16, device=dev)
        self.state = self._prepare(positions, self._validate_inputs(metadata, positions))

    def _validate_inputs(self, metadata, positions, *, out=None):
        ends, lengths, tails, pages = (getattr(metadata, n, None) for n in ("pool_query_ends", "pool_key_lens", "pool_tail_lens", "pool_page_table"))
        if (
            getattr(metadata, "cp_read_metadata", None) is not None or getattr(metadata, "cp_query_num_tokens", None) is not None
            or positions.shape != (self.rows,) or positions.dtype not in (torch.int32, torch.int64)
            or any(not isinstance(t, torch.Tensor) or t.device != positions.device or t.dtype != torch.int64 or t.shape != (self.batch,) for t in (ends, lengths, tails))
            or not isinstance(pages, torch.Tensor) or pages.device != positions.device
            or pages.dtype != torch.int32 or pages.ndim != 2 or pages.shape[0] != self.batch or not pages.shape[1]
            or (out is not None and pages.shape[1] != out.pages.shape[1])
        ):
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash KPool read metadata does not match bucket")
        return ends, lengths, tails, pages

    def _prepare(self, positions, inputs, *, out=None):
        return prepare_glm53_flash_kpool_read(positions, *inputs, self.row_ids, self.columns, topk=self.topk, pool_size=self.pool_size, out=out)

    @property
    def roots(self):
        return (*self.state, self.query_zero, self.weights_zero)

    def refresh(self, metadata, positions):
        inputs = self._validate_inputs(metadata, positions, out=self.state)
        from .glm53_flash_target_metadata import try_refresh_kpool_read_triton

        if not try_refresh_kpool_read_triton(self, metadata, positions):
            self._prepare(positions, inputs, out=self.state)


class DraftKPoolWriteAddresses(NamedTuple):
    history_rows: torch.Tensor
    cache_rows: torch.Tensor
    active: torch.Tensor
    completed: torch.Tensor


def plan_glm53_flash_draft_kpool_write(pages, requests, positions, lengths, slots, history_offsets, *, request_slots, tail_size, cache_pages, out=None):
    """Map active requests to safe KPool write addresses on device without host synchronization."""
    position = positions.long().clamp_min(0)
    live = (requests >= 0) & (requests < request_slots) & (positions >= 0) & (positions < lengths) & (slots != 0)
    history = requests.long().clamp(0, request_slots - 1)[:, None] * tail_size + (position[:, None] + history_offsets) % tail_size
    pool = position // 4
    token_page = pages.gather(1, ((pool // 128) * 4).clamp_max(pages.shape[1] - 1)[:, None]).long()
    page = token_page // 4
    cache_rows = (page.clamp(0, cache_pages - 1) * 128 + (pool % 128)[:, None]).contiguous()
    completed = live[:, None] & ((position % 4)[:, None] == 3) & (token_page >= 0) & (page < cache_pages)
    if out is not None:
        out.history_rows.copy_(history); out.cache_rows.copy_(cache_rows); out.active.copy_(live[:, None]); out.completed.copy_(completed)
        return out
    return DraftKPoolWriteAddresses(history, cache_rows, live[:, None], completed)


class KPoolDecodeBinding:
    """Maintain fixed-address KPool write metadata for a non-MTP Decode bucket."""

    def __init__(self, pages, requests, positions, lengths, output_slots, *, batch, pool_size, request_slots, tail_size, cache_pages):
        self.batch, self.width, self.pool_size = batch, 1, pool_size
        self.request_slots, self.tail_size, self.cache_pages, self.cache_slots = request_slots, tail_size, cache_pages, cache_pages * 128
        self.history_offsets = torch.arange(-(pool_size - 1), 1, dtype=torch.int64, device=output_slots.device)
        self.addresses = self._addresses(pages, requests, positions, lengths, output_slots)
        a = self.addresses
        # Each row needs a separate zero-offset allocation for capture.
        self.slot_buffers = tuple(
            (h.clone(), h[-1:].clone(), c.clone(), live.clone(), done.clone())
            for h, c, live, done in zip(a.history_rows, a.cache_rows, a.active[:, None], a.completed[:, None], strict=True)
        )

    def _addresses(self, pages, requests, positions, lengths, output_slots, *, out=None):
        if (
            self.pool_size != 4 or self.tail_size < 4 or self.cache_pages <= 0
            or not isinstance(pages, torch.Tensor) or pages.ndim != 2 or pages.shape[0] != self.batch
            or not pages.shape[1] or pages.dtype not in (torch.int32, torch.int64) or pages.device != output_slots.device
            or any(not isinstance(t, torch.Tensor) or t.shape != (self.batch,) or t.device != output_slots.device or t.dtype not in (torch.int32, torch.int64)
                   for t in (requests, positions, lengths, output_slots))
        ):
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash KPool Decode write metadata does not match bucket")
        return plan_glm53_flash_draft_kpool_write(
            pages, requests, positions, lengths, output_slots, self.history_offsets,
            request_slots=self.request_slots, tail_size=self.tail_size, cache_pages=self.cache_pages, out=out,
        )

    @property
    def roots(self):
        return (*self.addresses, *(t for group in zip(*self.slot_buffers) for t in group))

    def refresh(self, pages, requests, positions, lengths, output_slots):
        self._addresses(pages, requests, positions, lengths, output_slots, out=self.addresses)
        a = self.addresses
        for r, (history, current, cache, active, completed) in enumerate(self.slot_buffers):
            history.copy_(a.history_rows[r])
            current.copy_(a.history_rows[r, -1:])
            cache.copy_(a.cache_rows[r])
            active.copy_(a.active[r:r + 1])
            completed.copy_(a.completed[r:r + 1])


class KPoolWriteAddresses(NamedTuple):
    tail_rows: torch.Tensor
    pool_rows: torch.Tensor
    cache_rows: torch.Tensor
    active: torch.Tensor
    completed: torch.Tensor


class KPoolVerifyVectorizedBuffers(NamedTuple):
    tail_rows: torch.Tensor
    pool_rows: torch.Tensor
    active: torch.Tensor
    cache_rows: torch.Tensor
    completed: torch.Tensor


def _safe_inactive_slot(indices_1d, valid_1d, cand):
    return (~((cand[:, None] == indices_1d[None, :]) & valid_1d[None, :]).any(dim=1)).to(torch.int64).argmax()


def plan_glm53_flash_kpool_write(req, start, tail_start, write_loc, output_slots, effective_n, *, width, pool_size, request_slots, cache_slots, offsets=None, out=None):
    """Compute KPool write indices on device for a fixed-width Verify bucket without host synchronization."""
    batch, cand_pools = write_loc.shape
    tail_size = width + pool_size
    active = output_slots[:batch * width:width] != 0
    request = req[:batch].long().clamp(0, request_slots - 1)
    start, tail_start = start[:batch].long(), tail_start[:batch].long()
    token_off, pool_off, row_off = offsets if offsets is not None else tuple(torch.arange(n, device=write_loc.device) for n in (width, cand_pools, pool_size))
    ring_base = request[:, None] * tail_size
    tail_idx = (start[:, None] + token_off) % tail_size
    pool_idx = ((tail_start[:, None] + pool_off * pool_size)[:, None, :] + row_off[:, None]) % tail_size
    effective = width if effective_n is None else effective_n[:batch].long().clamp(0, width)
    closed = ((start + effective) // pool_size - start // pool_size).clamp(0, cand_pools)
    if out is not None:
        torch.add(ring_base, tail_idx, out=out.tail_rows)
        torch.add(ring_base[:, :, None], pool_idx, out=out.pool_rows)
        if write_loc.dtype == out.cache_rows.dtype:
            torch.clamp(write_loc, 0, cache_slots - 1, out=out.cache_rows)
        else:
            out.cache_rows.copy_(write_loc.clamp(0, cache_slots - 1))
        out.active.copy_(active[:, None, None])
        torch.logical_and(active[:, None], pool_off < closed[:, None], out=out.completed[:, :, 0, 0])
        return out
    return KPoolWriteAddresses(
        ring_base + tail_idx, ring_base[:, :, None] + pool_idx, write_loc.long().clamp(0, cache_slots - 1),
        active[:, None, None].expand(-1, width, 1).contiguous(),
        (active[:, None] & (pool_off < closed[:, None]))[:, :, None, None],
    )


class KPoolVerifyBinding:
    """Maintain fixed-address KPool write metadata and vectorized zero-offset buffers for a Verify bucket."""

    def __init__(self, plan, output_slots, *, batch, width, pool_size, request_slots, cache_slots):
        self.batch, self.width, self.pool_size, self.request_slots, self.cache_slots = batch, width, pool_size, request_slots, cache_slots
        cand_pools, dev = (width + pool_size - 1) // pool_size, output_slots.device
        self.offsets = tuple(torch.arange(n, device=dev) for n in (width, cand_pools, pool_size))
        self._validate_inputs(plan, output_slots)
        self.addresses = self._addresses(plan, output_slots)
        self.vectorized_buffers = None
        if request_slots > batch and cache_slots > batch * cand_pools:
            self._req_cand = torch.arange(batch + 1, device=dev, dtype=torch.int64)
            self._cache_cand = torch.arange(batch * cand_pools + 1, device=dev, dtype=torch.int64)
            self.vectorized_buffers = KPoolVerifyVectorizedBuffers(
                torch.empty((batch * width,), dtype=torch.int64, device=dev),
                torch.empty((pool_size * batch * cand_pools,), dtype=torch.int64, device=dev),
                torch.empty((batch * width, 1), dtype=torch.bool, device=dev),
                torch.empty((batch * cand_pools,), dtype=torch.int64, device=dev),
                torch.empty((batch * cand_pools, 1), dtype=torch.bool, device=dev),
            )
            self._sync_buffers()

    def _sync_buffers(self):
        addresses, bufs, tail_size = self.addresses, self.vectorized_buffers, self.width + self.pool_size
        batch, width = addresses.tail_rows.shape
        active_1d = addresses.active[:, 0, 0]
        req_ids = torch.div(addresses.tail_rows[:, 0], tail_size, rounding_mode="floor")
        safe_base = torch.where(active_1d, req_ids, _safe_inactive_slot(req_ids, active_1d, self._req_cand)) * tail_size
        bufs.tail_rows.copy_((safe_base[:, None] + addresses.tail_rows % tail_size).reshape(-1))
        bufs.pool_rows.copy_((safe_base[:, None, None] + addresses.pool_rows % tail_size).permute(1, 0, 2).reshape(-1))
        bufs.active.copy_(addresses.active.reshape(batch * width, 1))
        comp_flat, cache_flat = addresses.completed.reshape(-1), addresses.cache_rows.reshape(-1)
        bufs.cache_rows.copy_(torch.where(comp_flat, cache_flat, _safe_inactive_slot(cache_flat, comp_flat, self._cache_cand)))
        bufs.completed.copy_(comp_flat[:, None])

    def _validate_inputs(self, plan, output_slots):
        count = (self.width + self.pool_size - 1) // self.pool_size
        if plan is None or plan.num_draft_tokens != self.width or plan.write_loc.shape != (self.batch, count) or output_slots.shape != (self.batch * self.width,):
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash KPool write plan does not match Verify bucket")
        vectors = (plan.req, plan.write_start, plan.tail_logical_start, *(t for t in (plan.effective_n_per_batch,) if t is not None))
        if any(t.ndim != 1 or t.numel() < self.batch for t in vectors) or any(
            t.device != output_slots.device or t.dtype not in (torch.int32, torch.int64) for t in (*vectors, plan.write_loc, output_slots)
        ):
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash KPool write plan has incompatible metadata tensors")

    def _addresses(self, plan, output_slots, *, out=None):
        return plan_glm53_flash_kpool_write(
            plan.req, plan.write_start, plan.tail_logical_start, plan.write_loc, output_slots, plan.effective_n_per_batch,
            width=self.width, pool_size=self.pool_size, request_slots=self.request_slots, cache_slots=self.cache_slots, offsets=self.offsets, out=out,
        )

    @property
    def roots(self):
        return (*self.addresses, *self.vectorized_buffers) if self.vectorized_buffers is not None else tuple(self.addresses)

    def refresh(self, plan, output_slots):
        self._validate_inputs(plan, output_slots)
        from .glm53_flash_target_metadata import try_refresh_kpool_write_triton

        if try_refresh_kpool_write_triton(self, plan, output_slots):
            return
        self._addresses(plan, output_slots, out=self.addresses)
        if self.vectorized_buffers is not None:
            self._sync_buffers()


def _tree_reduce(items, op):
    level = list(items)
    while len(level) > 1:
        level = [op(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)] + ([level[-1]] if len(level) % 2 else [])
    return level[0]


def _kpool_softmax_ops(capture):
    if capture is None:
        return (lambda v, to_fp32: v.float() if to_fp32 else v.bfloat16(), torch.add, torch.sub, torch.mul,
                torch.div, torch.maximum, torch.exp, lambda t, start, count: t[start:start + count])
    from .operators.glm53_flash_kpool_ops import record_glm53_flash_kpool_binary, record_glm53_flash_kpool_cast, record_glm53_flash_kpool_exp, slice_glm53_flash_kpool_rows

    return (
        partial(record_glm53_flash_kpool_cast, capture),
        *(partial(record_glm53_flash_kpool_binary, capture, n) for n in ("Add", "Sub", "Mul", "Div", "Maximum")),
        partial(record_glm53_flash_kpool_exp, capture),
        partial(slice_glm53_flash_kpool_rows, capture),
    )


def _reduce_kpool_fp32(k_rows, s_rows, ape, ops, ape_rows):
    cast, add, sub, mul, div, maximum, exp, row_slice = ops
    rows = len(k_rows)
    ape_parts = ape_rows if ape_rows is not None else [row_slice(ape, r, 1) for r in range(rows)]
    shifted = [add(s_rows[r], ape_parts[r]) for r in range(rows)]
    peak = _tree_reduce(shifted, maximum)
    weights = [exp(sub(s, peak)) for s in shifted]
    return cast(div(_tree_reduce([mul(k_rows[r], weights[r]) for r in range(rows)], add), _tree_reduce(weights, add)), to_fp32=False)


def _pool_glm53_flash_fp32_online(keys, scores, ape, *, capture=None, ape_rows=None, ape_3d=None):
    rows, count, cols = scores.shape
    if capture is not None and ape_3d is not None and rows == 4 and cols == 128 and ape_3d.shape == (4, 1, 128) and ape_3d.dtype == torch.float32:
        from .operators.glm53_flash_kpool_ops import record_glm53_flash_kpool_softmax_pool

        return record_glm53_flash_kpool_softmax_pool(capture, keys, scores, ape_3d)
    ops = _kpool_softmax_ops(capture)
    cast, row_slice = ops[0], ops[-1]
    kf, sf = (cast(t.flatten(0, 1), to_fp32=True) for t in (keys, scores))
    k_rows, s_rows = ([row_slice(t, r * count, count) for r in range(rows)] for t in (kf, sf))
    return _reduce_kpool_fp32(k_rows, s_rows, ape, ops, ape_rows)


def _write_ops(capture):
    if capture is None:
        return (lambda t, r: t.index_select(0, r)), _update_rows, None
    from .operators.glm53_flash_kpool_ops import gather_glm53_flash_kpool_rows, scatter_glm53_flash_kpool_rows, update_glm53_flash_kpool_rows

    return partial(gather_glm53_flash_kpool_rows, capture), partial(update_glm53_flash_kpool_rows, capture), partial(scatter_glm53_flash_kpool_rows, capture)


def apply_glm53_flash_draft_kpool_write(state, key, score, ape, addresses, *, capture=None, slot_buffers=None, ape_rows=None):
    """Update Decode cache aliases in request order using the current FP32 score before storage conversion."""
    gather, update, _ = _write_ops(capture)
    ops = _kpool_softmax_ops(capture)
    cast, row_slice = ops[0], ops[-1]
    index, tail_keys, tail_scores = (t.detach().view(-1, 128) for t in state)
    rows = key.shape[0]
    key_rows, score_rows = tuple(row_slice(key, i, 1) for i in range(rows)), tuple(row_slice(score, i, 1) for i in range(rows))
    stored_score = score if score.dtype == torch.bfloat16 else cast(score, to_fp32=False)
    stored_score_rows = score_rows if stored_score is score else tuple(row_slice(stored_score, i, 1) for i in range(rows))
    for row in range(rows):
        if slot_buffers is not None:
            h_rows, cur_row, c_row, act, comp = slot_buffers[row]
        else:
            h_rows, c_row, act, comp = addresses.history_rows[row], addresses.cache_rows[row], addresses.active[row:row + 1], addresses.completed[row:row + 1]
            cur_row = h_rows[-1:]
        h_keys, h_scores = gather(tail_keys, h_rows), gather(tail_scores, h_rows)
        hk3_f, hs3_f = cast(row_slice(h_keys, 0, 3), to_fp32=True), cast(row_slice(h_scores, 0, 3), to_fp32=True)
        cur_kf = cast(key_rows[row], to_fp32=True)
        cur_sf = cast(score_rows[row], to_fp32=True) if score_rows[row].dtype == torch.bfloat16 else score_rows[row]
        k_list = [row_slice(hk3_f, i, 1) for i in range(3)] + [cur_kf]
        s_list = [row_slice(hs3_f, i, 1) for i in range(3)] + [cur_sf]
        pooled = _reduce_kpool_fp32(k_list, s_list, ape, ops, ape_rows)
        tail_keys = update(tail_keys, cur_row, act, key_rows[row], previous=row_slice(h_keys, 3, 1))
        tail_scores = update(tail_scores, cur_row, act, stored_score_rows[row], previous=row_slice(h_scores, 3, 1))
        index = update(index, c_row, comp, pooled)
    return tuple(t.view(root.shape) for t, root in zip((index, tail_keys, tail_scores), state, strict=True))


def _update_rows(table, rows, valid, values, *, previous=None):
    if previous is None:
        previous = table.index_select(0, rows)
    return table.index_copy_(0, rows, torch.where(valid, values, previous))


def apply_glm53_flash_kpool_write(index, key, score, tail_key, tail_score, ape, addresses, *, capture=None, direct_tail=False, ape_rows=None, ape_3d=None, vectorized_buffers=None):
    """Vectorized O(1)-node Verify KPool write, falling back to a per-request eager reference when unbuffered."""
    if capture is not None and vectorized_buffers is None:
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KPool capture requires vectorized_buffers")
    gather, update, scatter = _write_ops(capture)
    batch, width = addresses.tail_rows.shape
    pool_size, cand_pools, cols = addresses.pool_rows.shape[1], addresses.pool_rows.shape[2], key.shape[-1]
    index, tail_key, tail_score = index.view(-1, cols), tail_key.view(-1, cols), tail_score.view(-1, cols)
    key_2d, score_2d = key.view(batch * width, cols), score.view(batch * width, cols)
    if vectorized_buffers is not None:
        vb = vectorized_buffers
        if direct_tail and batch == 1 and scatter is not None:
            tail_key, tail_score = scatter(tail_key, vb.tail_rows, key_2d), scatter(tail_score, vb.tail_rows, score_2d)
        else:
            tail_key, tail_score = update(tail_key, vb.tail_rows, vb.active, key_2d), update(tail_score, vb.tail_rows, vb.active, score_2d)
        shape = (pool_size, batch * cand_pools, cols)
        pooled = _pool_glm53_flash_fp32_online(gather(tail_key, vb.pool_rows).view(shape), gather(tail_score, vb.pool_rows).view(shape), ape, capture=capture, ape_rows=ape_rows, ape_3d=ape_3d)
        update(index, vb.cache_rows, vb.completed, pooled)
        return
    for req in range(batch):
        tail_key = update(tail_key, addresses.tail_rows[req], addresses.active[req], key_2d[req * width:(req + 1) * width])
        tail_score = update(tail_score, addresses.tail_rows[req], addresses.active[req], score_2d[req * width:(req + 1) * width])
        p_rows, shape = addresses.pool_rows[req].flatten(), (pool_size, cand_pools, cols)
        pooled = _pool_glm53_flash_fp32_online(gather(tail_key, p_rows).view(shape), gather(tail_score, p_rows).view(shape), ape, capture=None, ape_rows=ape_rows)
        for p in range(cand_pools):
            index = update(index, addresses.cache_rows[req, p:p + 1], addresses.completed[req, p], pooled[p:p + 1])


def add_glm53_flash_indexer_capture_ops(operators):
    """Add the KPool indexer projection limits ahead of generic MatMul."""
    from .operators.glm53_flash_native_contracts import Glm53FlashDraftIndexerQueryMatMul, Glm53FlashDraftIndexerSmallMatMul

    for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype"):
        operators[name] = [Glm53FlashDraftIndexerQueryMatMul, *Glm53FlashDraftIndexerSmallMatMul, *operators[name]]
