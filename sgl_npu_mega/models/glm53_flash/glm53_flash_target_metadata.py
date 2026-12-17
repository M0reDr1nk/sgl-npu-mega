"""GLM-5.3-Flash pre-graph Triton metadata refresh and KDA state preseed kernels for Target Verify."""

import logging
from functools import partial

import torch

logger = logging.getLogger(__name__)
_DISABLED_VERIFY_TRITON: set[str] = set()

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None


_preseed_kda_states_batched_kernel = None
_refresh_kda_verify_kernel = None
_refresh_kpool_write_kernel = None
_refresh_kpool_read_kernel = None
if triton is not None:

    @triton.jit
    def _preseed_kda_states_batched_kernel(
        SRC_PTR, DST_PTR, KDA_VALID_PTR, KDA_SOURCE_PTR, KDA_DEST_PTR,
        LAYER_STRIDE_SRC: tl.constexpr, LAYER_STRIDE_DST: tl.constexpr,
        SLOT_ELEMS: tl.constexpr, BLOCK_ELEMS: tl.constexpr,
    ):
        layer_id, batch_idx = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if tl.load(KDA_VALID_PTR + batch_idx).to(tl.int32) != 0:
            src, dst = tl.load(KDA_SOURCE_PTR + batch_idx).to(tl.int64), tl.load(KDA_DEST_PTR + batch_idx).to(tl.int64)
            src_base, dst_base = layer_id * LAYER_STRIDE_SRC + src * SLOT_ELEMS, layer_id * LAYER_STRIDE_DST + dst * SLOT_ELEMS
            for off in range(0, SLOT_ELEMS, BLOCK_ELEMS):
                idx = off + tl.arange(0, BLOCK_ELEMS)
                tl.store(DST_PTR + dst_base + idx, tl.load(SRC_PTR + src_base + idx))

    @triton.jit
    def _refresh_kda_verify_kernel(
        WORK_PTR, SCRATCH_PTR, QUERY_PTR,
        CONV_PTR, VALID_PTR, INVALID_PTR, LENGTHS_PTR, BOUNDS_PTR,
        SOURCE_PTR, DEST_PTR, INDICES_PTR,
        WORK_SLOTS: tl.constexpr, SCRATCH_SLOTS: tl.constexpr,
        BATCH: tl.constexpr, WIDTH: tl.constexpr, B_PAD: tl.constexpr,
        HAS_QUERY: tl.constexpr,
    ):
        rows = tl.arange(0, B_PAD).to(tl.int64)
        rmask = rows < BATCH
        working = tl.load(WORK_PTR + rows, mask=rmask, other=-1).to(tl.int64)
        scratch = tl.load(SCRATCH_PTR + rows, mask=rmask, other=-1).to(tl.int64)
        valid = rmask & (working >= 0) & (working < WORK_SLOTS) & (scratch >= 0) & (scratch < SCRATCH_SLOTS)
        if HAS_QUERY:
            q0 = tl.load(QUERY_PTR).to(tl.int64)
            q_prev = tl.load(QUERY_PTR + rows, mask=rmask, other=0).to(tl.int64)
            q_next = tl.load(QUERY_PTR + rows + 1, mask=rmask, other=0).to(tl.int64)
            valid = valid & (q0 == 0) & ((q_next - q_prev) == WIDTH)

        conv = tl.where(valid, working, -1)
        tl.store(CONV_PTR + rows, conv, mask=rmask)

        # Preserve original row order so RecurrentKda aligns with Q/K/V, gate, beta, and O-Norm.
        # Tail invalid rows beyond active_end are skipped via zero-length cu_seqlens intervals,
        # while interior invalid rows are routed to a free scratch slot and masked out after KDA.
        # The plan already owns immutable identity token and inverse orders.
        tl.store(VALID_PTR + rows, valid, mask=rmask)
        tl.store(INVALID_PTR + rows, rmask & (~valid), mask=rmask)

        active_end = tl.max(tl.where(valid, rows + 1, 0), axis=0)
        run_row = rmask & (rows < active_end)
        tl.store(LENGTHS_PTR + rows, tl.where(run_row, WIDTH, 0).to(tl.int32), mask=rmask)

        tl.store(BOUNDS_PTR, tl.zeros((), dtype=tl.int32))
        b_next = (tl.minimum(rows + 1, active_end) * WIDTH).to(tl.int32)
        tl.store(BOUNDS_PTR + rows + 1, b_next, mask=rmask)

        rcand = tl.arange(0, B_PAD).to(tl.int64)
        used_s = tl.sum(((rcand[:, None] == scratch[None, :]) & valid[None, :]).to(tl.int32), axis=1) > 0
        free_s = (~used_s) & (rcand < BATCH)
        safe_slot = tl.minimum(tl.min(tl.where(free_s, rcand, BATCH), axis=0), SCRATCH_SLOTS - 1)

        src_clamped = tl.where(valid, tl.minimum(tl.maximum(working, 0), WORK_SLOTS - 1), 0)
        dst_slot = tl.where(valid, tl.minimum(tl.maximum(scratch, 0), SCRATCH_SLOTS - 1), safe_slot)
        dst_start = dst_slot * WIDTH
        tl.store(SOURCE_PTR + rows, src_clamped, mask=rmask)
        tl.store(DEST_PTR + rows, dst_start, mask=rmask)
        t = tl.arange(0, 8)
        tl.store(INDICES_PTR + rows[:, None] * WIDTH + t[None, :], dst_start[:, None].to(tl.int32) + t[None, :],
                 mask=rmask[:, None] & (t[None, :] < WIDTH))

    @triton.jit
    def _refresh_kpool_write_kernel(
        REQ_PTR, START_PTR, TSTART_PTR, WLOC_PTR, OUT_SLOTS_PTR, EFF_PTR,
        ADDR_TAIL_PTR, ADDR_POOL_PTR, ADDR_CACHE_PTR, ADDR_ACTIVE_PTR, ADDR_COMP_PTR,
        VB_TAIL_PTR, VB_POOL_PTR, VB_ACTIVE_PTR, VB_CACHE_PTR, VB_COMP_PTR,
        REQ_SLOTS: tl.constexpr, CACHE_SLOTS: tl.constexpr,
        BATCH: tl.constexpr, WIDTH: tl.constexpr, POOL_SIZE: tl.constexpr, CAND_POOLS: tl.constexpr,
        B_PAD: tl.constexpr, RC_PAD: tl.constexpr, BC_PAD: tl.constexpr, CC_PAD: tl.constexpr,
        HAS_EFF: tl.constexpr,
    ):
        TAIL_SIZE: tl.constexpr = WIDTH + POOL_SIZE
        BC: tl.constexpr = BATCH * CAND_POOLS

        rows = tl.arange(0, B_PAD).to(tl.int64)
        rmask = rows < BATCH
        req_raw = tl.load(REQ_PTR + rows, mask=rmask, other=0).to(tl.int64)
        request = tl.minimum(tl.maximum(req_raw, 0), REQ_SLOTS - 1)
        start = tl.load(START_PTR + rows, mask=rmask, other=0).to(tl.int64)
        tstart = tl.load(TSTART_PTR + rows, mask=rmask, other=0).to(tl.int64)
        first_slot = tl.load(OUT_SLOTS_PTR + rows * WIDTH, mask=rmask, other=0).to(tl.int64)
        active = rmask & (first_slot != 0)

        # Find smallest free request slot in [0, BATCH] for inactive rows.
        rcand = tl.arange(0, RC_PAD).to(tl.int64)
        used_r = tl.sum(((rcand[:, None] == request[None, :]) & active[None, :]).to(tl.int32), axis=1) > 0
        free_r = (~used_r) & (rcand < (BATCH + 1))
        safe_req = tl.min(tl.where(free_r, rcand, BATCH + 1), axis=0)

        ring_base = request * TAIL_SIZE
        safe_base = tl.where(active, request, safe_req) * TAIL_SIZE
        # Materialize the entire fixed-width bucket instead of issuing strided stores per token.
        t = tl.arange(0, 8)
        off = rows[:, None] * WIDTH + t[None, :]
        mask = rmask[:, None] & (t[None, :] < WIDTH)
        t_mod = (((start[:, None] + t[None, :]) % TAIL_SIZE) + TAIL_SIZE) % TAIL_SIZE
        tl.store(ADDR_TAIL_PTR + off, ring_base[:, None] + t_mod, mask=mask)
        tl.store(VB_TAIL_PTR + off, safe_base[:, None] + t_mod, mask=mask)
        tl.store(ADDR_ACTIVE_PTR + off, active[:, None], mask=mask)
        tl.store(VB_ACTIVE_PTR + off, active[:, None], mask=mask)

        rp = tl.arange(0, POOL_SIZE * CAND_POOLS)
        r, p = rp // CAND_POOLS, rp % CAND_POOLS
        ts = tstart[:, None] + (p * POOL_SIZE + r)[None, :]
        p_mod = ((ts % TAIL_SIZE) + TAIL_SIZE) % TAIL_SIZE
        addr = rows[:, None] * (POOL_SIZE * CAND_POOLS) + rp[None, :]
        vb = (r[None, :] * BATCH + rows[:, None]) * CAND_POOLS + p[None, :]
        tl.store(ADDR_POOL_PTR + addr, ring_base[:, None] + p_mod, mask=rmask[:, None])
        tl.store(VB_POOL_PTR + vb, safe_base[:, None] + p_mod, mask=rmask[:, None])

        bc = tl.arange(0, BC_PAD).to(tl.int64)
        bcmask = bc < BC
        b_idx = bc // CAND_POOLS
        p_idx = bc % CAND_POOLS
        b_start = tl.load(START_PTR + b_idx, mask=bcmask, other=0).to(tl.int64)
        b_slot = tl.load(OUT_SLOTS_PTR + b_idx * WIDTH, mask=bcmask, other=0).to(tl.int64)
        b_active = bcmask & (b_slot != 0)
        if HAS_EFF:
            b_eff = tl.minimum(tl.maximum(tl.load(EFF_PTR + b_idx, mask=bcmask, other=WIDTH).to(tl.int64), 0), WIDTH)
        else:
            b_eff = tl.full([BC_PAD], WIDTH, dtype=tl.int64)
        s_end = b_start + b_eff
        q_end = tl.where(s_end >= 0, s_end // POOL_SIZE, -((-s_end + POOL_SIZE - 1) // POOL_SIZE))
        q_beg = tl.where(b_start >= 0, b_start // POOL_SIZE, -((-b_start + POOL_SIZE - 1) // POOL_SIZE))
        closed = tl.minimum(tl.maximum(q_end - q_beg, 0), CAND_POOLS)
        comp = b_active & (p_idx < closed)

        wloc_raw = tl.load(WLOC_PTR + bc, mask=bcmask, other=0).to(tl.int64)
        wloc = tl.minimum(tl.maximum(wloc_raw, 0), CACHE_SLOTS - 1)
        tl.store(ADDR_CACHE_PTR + bc, wloc, mask=bcmask)
        tl.store(ADDR_COMP_PTR + bc, comp, mask=bcmask)
        tl.store(VB_COMP_PTR + bc, comp, mask=bcmask)

        # Find smallest free cache slot in [0, BC] for incomplete candidate pools.
        ccand = tl.arange(0, CC_PAD).to(tl.int64)
        used_c = tl.sum(((ccand[:, None] == wloc[None, :]) & comp[None, :]).to(tl.int32), axis=1) > 0
        free_c = (~used_c) & (ccand < (BC + 1))
        safe_cache = tl.min(tl.where(free_c, ccand, BC + 1), axis=0)
        tl.store(VB_CACHE_PTR + bc, tl.where(comp, wloc, safe_cache), mask=bcmask)

    @triton.jit
    def _refresh_kpool_read_kernel(
        POS_PTR, ENDS_IN_PTR, LENS_IN_PTR, TAILS_IN_PTR, PAGES_IN_PTR,
        ENDS_OUT_PTR, LENS_OUT_PTR, TAILS_OUT_PTR, PAGES_OUT_PTR,
        KEEP_PTR, REPL_PTR,
        BATCH: tl.constexpr, PAGE_COLS: tl.constexpr,
        TOPK: tl.constexpr, POOL_SIZE: tl.constexpr, COLS: tl.constexpr,
        B_PAD: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row == 0:
            b = tl.arange(0, B_PAD).to(tl.int64)
            bmask = b < BATCH
            ends_v = tl.load(ENDS_IN_PTR + b, mask=bmask, other=0).to(tl.int64)
            lens_v = tl.maximum(tl.load(LENS_IN_PTR + b, mask=bmask, other=1).to(tl.int64), 1)
            tails_v = tl.load(TAILS_IN_PTR + b, mask=bmask, other=0).to(tl.int64)
            tl.store(ENDS_OUT_PTR + b, ends_v, mask=bmask)
            tl.store(LENS_OUT_PTR + b, lens_v, mask=bmask)
            tl.store(TAILS_OUT_PTR + b, tails_v, mask=bmask)
            total_pages = BATCH * PAGE_COLS
            for poff in range(0, total_pages, BLOCK_C):
                pidx = poff + tl.arange(0, BLOCK_C).to(tl.int64)
                pmask = pidx < total_pages
                tl.store(PAGES_OUT_PTR + pidx, tl.load(PAGES_IN_PTR + pidx, mask=pmask, other=0), mask=pmask)

        end_last = tl.load(ENDS_IN_PTR + (BATCH - 1)).to(tl.int64)
        valid = row < end_last
        pos = tl.load(POS_PTR + row).to(tl.int64)
        visible = tl.where(valid, pos, 0) + 1
        q_vis = tl.where(visible >= 0, visible // POOL_SIZE, -((-visible + POOL_SIZE - 1) // POOL_SIZE))
        tail_start = q_vis * POOL_SIZE
        history = tl.minimum(tail_start, TOPK)
        tail_len = visible - tail_start
        row_base = row * COLS
        for coff in range(0, COLS, BLOCK_C):
            col = coff + tl.arange(0, BLOCK_C).to(tl.int64)
            cmask = col < COLS
            keep_h = valid & (col < history)
            tail_col = col - history
            keep_t = valid & (tail_col >= 0) & (tail_col < tail_len)
            repl = tl.where(keep_t, (tail_start + tail_col).to(tl.int32), -1)
            tl.store(KEEP_PTR + row_base + col, keep_h, mask=cmask)
            tl.store(REPL_PTR + row_base + col, repl, mask=cmask)


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def _launch_triton(name: str, kernel, grid, args, *, warmup: bool) -> bool:
    try:
        (partial(kernel.warmup, grid=grid) if warmup else kernel[grid])(*args)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to eager refresh without failing the step.
        logger.info("[sgl_npu_mega] Verify %s Triton refresh disabled: %s", name, exc)
        _DISABLED_VERIFY_TRITON.add(name)
        return False


def try_refresh_kda_verify_triton(plan, out, working, scratch, query, *, warmup: bool = False) -> bool:
    """Refresh KDA metadata in one Verify launch."""
    name = "kda"
    if triton is None or name in _DISABLED_VERIFY_TRITON or plan.decode_mode or working.device.type != "npu":
        return False
    batch, width = int(plan.rows.numel()), int(plan.width)
    int_types = (torch.int32, torch.int64)
    if (
        not (1 <= batch <= 16 and 1 <= width <= 8) or int(plan.scratch_slots) < batch
        or out.bounds is None or out.invalid is None
        or working.shape != (batch,) or scratch is None or scratch.shape != (batch,)
        or working.dtype not in int_types or scratch.dtype not in int_types
        or scratch.device != working.device or not working.is_contiguous() or not scratch.is_contiguous()
        or any(t is not None and not t.is_contiguous() for t in out)
    ):
        return False
    has_query = query is not None
    if has_query and (query.shape != (batch + 1,) or query.dtype not in int_types or query.device != working.device or not query.is_contiguous()):
        return False
    return _launch_triton(
        name, _refresh_kda_verify_kernel, (1,),
        (
            working, scratch, query if has_query else working,
            out.conv_slots, out.valid, out.invalid, out.lengths, out.bounds,
            out.source, out.dest, out.indices,
            int(plan.working_slots), int(plan.scratch_slots), batch, width, _next_pow2(batch), has_query,
        ),
        warmup=warmup,
    )


def try_refresh_kpool_write_triton(binding, plan, output_slots, *, warmup: bool = False, force_has_eff: bool | None = None) -> bool:
    """Refresh Verify KPool write addresses and vectorized buffers in one Triton launch."""
    vb = binding.vectorized_buffers
    if triton is None or "kpool_write" in _DISABLED_VERIFY_TRITON or vb is None or output_slots.device.type != "npu":
        return False
    batch, width, pool_size = int(binding.batch), int(binding.width), int(binding.pool_size)
    cand_pools = (width + pool_size - 1) // pool_size
    bc = batch * cand_pools
    eff = plan.effective_n_per_batch
    if (
        not (1 <= batch <= 16 and 1 <= width <= 8 and pool_size == 4 and cand_pools in (1, 2))
        or binding.request_slots <= batch or binding.cache_slots <= bc
        or any(t is not None and not t.is_contiguous() for t in (plan.req, plan.write_start, plan.tail_logical_start, plan.write_loc, output_slots, eff, *binding.addresses, *vb))
    ):
        return False
    has_eff = (eff is not None) if force_has_eff is None else bool(force_has_eff)
    addr = binding.addresses
    return _launch_triton(
        "kpool_write", _refresh_kpool_write_kernel, (1,),
        (
            plan.req, plan.write_start, plan.tail_logical_start, plan.write_loc, output_slots,
            eff if (has_eff and eff is not None) else plan.req,
            addr.tail_rows, addr.pool_rows, addr.cache_rows, addr.active, addr.completed,
            vb.tail_rows, vb.pool_rows, vb.active, vb.cache_rows, vb.completed,
            int(binding.request_slots), int(binding.cache_slots), batch, width, pool_size, cand_pools,
            _next_pow2(batch), _next_pow2(batch + 1), _next_pow2(bc), _next_pow2(bc + 1), has_eff,
        ),
        warmup=warmup,
    )


def try_refresh_kpool_read_triton(binding, metadata, positions, *, warmup: bool = False) -> bool:
    """Refresh KPool read metadata in one Triton launch."""
    if triton is None or "kpool_read" in _DISABLED_VERIFY_TRITON or positions.device.type != "npu":
        return False
    batch, rows = int(binding.batch), int(binding.rows)
    if not (1 <= batch <= 16 and rows > 0):
        return False
    ends, lengths, tails, pages = (getattr(metadata, n, None) for n in ("pool_query_ends", "pool_key_lens", "pool_tail_lens", "pool_page_table"))
    st = binding.state
    if any(not t.is_contiguous() for t in (positions, ends, lengths, tails, pages, *st)):
        return False
    return _launch_triton(
        "kpool_read", _refresh_kpool_read_kernel, (rows,),
        (
            positions, ends, lengths, tails, pages, st.ends, st.lengths, st.tails, st.pages,
            st.keep_history, st.replacement, batch, int(pages.shape[1]), int(binding.topk), int(binding.pool_size),
            int(binding.topk + binding.pool_size - 1), _next_pow2(batch), 512,
        ),
        warmup=warmup,
    )


def warmup_verify_refresh_triton(bindings) -> None:
    """AOT-compile Verify entry Triton kernels independently during startup capture."""
    if triton is None or getattr(bindings, "decode_mode", True):
        return
    try:
        working, query, scratch = bindings._kda_inputs(bindings.inputs())
    except Exception:  # noqa: BLE001
        return
    if getattr(bindings, "batch_size", 1) > 1:
        args = bindings.kda_plan, bindings.kda, working, scratch, query
        try_refresh_kda_verify_triton(*args, warmup=True)
    if bindings.kpool is not None:
        try:
            md = bindings.full.forward_metadata
            if (plan := getattr(md, "kpool_write_plan", None)) is not None:
                out_slots = bindings._output_slots()
                for has_eff in (False, True):
                    try_refresh_kpool_write_triton(bindings.kpool, plan, out_slots, warmup=True, force_has_eff=has_eff)
            if bindings.kpool_read is not None:
                try_refresh_kpool_read_triton(bindings.kpool_read, md, bindings._runner_slot("positions"), warmup=True)
        except Exception:  # noqa: BLE001
            pass
    try:
        preseed_kda_states(bindings, warmup=True)
    except Exception:  # noqa: BLE001
        pass


def _preseed_kda_states_eager(bindings, *, disjoint_padding=False) -> None:
    """Copy initial recurrent states for valid rows across KDA layers using PyTorch without host sync."""
    pairs = getattr(bindings, "kda_preseed_pairs", None)
    if not pairs:
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA preseed pairs are unavailable")
    kda = bindings.kda
    valid, source, dest = kda.valid, kda.source, kda.dest
    batch_size = int(getattr(bindings, "batch_size", int(valid.numel())))
    if not disjoint_padding:
        # External metadata may alias a valid destination with padding. Give all
        # writers to that slot the same valid source, using fixed-size device ops.
        matches = (dest[:, None] == dest[None, :]) & valid[None, :]
        valid = matches.any(dim=1)
        owner = matches.int().argmax(dim=1)
        source = torch.where(valid, source.index_select(0, owner), 0)
    mask = valid.view(batch_size, 1, 1, 1)
    for temporal, scratch in pairs:
        src_states = temporal.index_select(0, source)
        dst_states = scratch.index_select(0, dest)
        scratch.index_copy_(0, dest, torch.where(mask, src_states, dst_states))


def preseed_kda_states(bindings, *, warmup=False, disjoint_padding=False):
    """Preseed initial recurrent states across all 34 KDA layers (BS=1..16) before Verify replay."""
    if (
        getattr(bindings, "decode_mode", False) or not getattr(bindings, "kda_preseed_required", True)
        or (batch_size := int(getattr(bindings, "batch_size", 1))) <= 0
    ):
        return
    plan = getattr(bindings, "kda_preseed", None)
    if triton is not None and "preseed" not in _DISABLED_VERIFY_TRITON and plan is not None:
        src_base, dst_base, num_layers, slot_elems, layer_stride_src, layer_stride_dst = plan
        kda = bindings.kda
        if _launch_triton(
            "preseed", _preseed_kda_states_batched_kernel, (num_layers, batch_size),
            (
                src_base, dst_base, kda.valid, kda.source, kda.dest,
                layer_stride_src, layer_stride_dst, slot_elems, 16384 if slot_elems % 16384 == 0 else 4096,
            ),
            warmup=warmup,
        ):
            return
    if warmup:
        return
    _preseed_kda_states_eager(bindings, disjoint_padding=disjoint_padding)
