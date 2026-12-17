"""GLM-5.3-Flash fused and stepwise Draft capture, staging, and replay."""

import logging
from contextlib import contextmanager
from functools import partial
from itertools import chain
from time import perf_counter
from types import SimpleNamespace

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

from sgl_npu_mega.integration.routing import admit_replay, all_admit
from sgl_npu_mega.integration.tensor_bind import AddressChangedError, copy_into

from .glm53_flash_bridge import MAX_SERVING_BATCH_SIZE, ModelArgsGLM5_3Flash, static_tuning_enabled, use_flash_prepared_collectives
from .glm53_flash_compat import draft_local_top1_enabled, share_draft_pages_enabled
from .glm53_flash_session import FlashGraphStrategy, _storage, _view, capture_draft_suffix, write_json_binding

logger = logging.getLogger(__name__)
_MAX_I32 = (1 << 31) - 1


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


_stage_draft_suffix_4step_kernel = None
if triton is not None:

    @triton.jit
    def _stage_draft_suffix_4step_kernel(
        TOKEN_PAGES_PTR, REQ_IDX_PTR, SEQ_LENS_PTR, OUT_LOC_PTR,
        SLOT0_PTR, SLOT1_PTR, SLOT2_PTR, SLOT3_PTR,
        PAGE0_PTR, PAGE1_PTR, PAGE2_PTR, PAGE3_PTR,
        KV0_PTR, KV1_PTR, KV2_PTR, KV3_PTR,
        STRIDE0, STRIDE1, MAX_REQ_ROWS,
        OFF0, OFF1, OFF2, OFF3,
        PAGE_COLS: tl.constexpr, PAGE_SIZE: tl.constexpr,
        STEPS: tl.constexpr, BLOCK_P: tl.constexpr,
        SLOT_DST_IS_I64: tl.constexpr, SHARE_PAGES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        # Mask out-of-range req_idx to zero pages instead of reading another request's page table.
        ridx_raw = tl.load(REQ_IDX_PTR + row).to(tl.int64)
        valid_r = (ridx_raw >= 0) & (ridx_raw < MAX_REQ_ROWS)
        ridx = tl.where(valid_r, ridx_raw, 0)
        base_kv = tl.load(SEQ_LENS_PTR + row).to(tl.int64)

        slot_base = row * STEPS
        s0 = tl.load(OUT_LOC_PTR + slot_base + 0)
        s1 = tl.load(OUT_LOC_PTR + slot_base + 1)
        s2 = tl.load(OUT_LOC_PTR + slot_base + 2)
        s3 = tl.load(OUT_LOC_PTR + slot_base + 3)
        if SLOT_DST_IS_I64:
            tl.store(SLOT0_PTR + row, s0.to(tl.int64))
            tl.store(SLOT1_PTR + row, s1.to(tl.int64))
            tl.store(SLOT2_PTR + row, s2.to(tl.int64))
            tl.store(SLOT3_PTR + row, s3.to(tl.int64))
        else:
            tl.store(SLOT0_PTR + row, s0.to(tl.int32))
            tl.store(SLOT1_PTR + row, s1.to(tl.int32))
            tl.store(SLOT2_PTR + row, s2.to(tl.int32))
            tl.store(SLOT3_PTR + row, s3.to(tl.int32))

        tl.store(KV0_PTR + row, (base_kv + OFF0).to(tl.int32))
        tl.store(KV1_PTR + row, (base_kv + OFF1).to(tl.int32))
        tl.store(KV2_PTR + row, (base_kv + OFF2).to(tl.int32))
        tl.store(KV3_PTR + row, (base_kv + OFF3).to(tl.int32))

        # Compute all page-table offsets in int64 to prevent 32-bit overflow on large tables.
        src_base = ridx * STRIDE0
        dst_base = row * PAGE_COLS
        for col_off in range(0, PAGE_COLS, BLOCK_P):
            col = (col_off + tl.arange(0, BLOCK_P)).to(tl.int64)
            cmask = col < PAGE_COLS
            raw_v = tl.load(TOKEN_PAGES_PTR + src_base + col * STRIDE1, mask=cmask & valid_r, other=0).to(tl.int64)
            page_v = tl.where(raw_v >= 0, raw_v // PAGE_SIZE, -((-raw_v + PAGE_SIZE - 1) // PAGE_SIZE)).to(tl.int32)
            dst_off = dst_base + col
            tl.store(PAGE0_PTR + dst_off, page_v, mask=cmask)
            if not SHARE_PAGES:
                tl.store(PAGE1_PTR + dst_off, page_v, mask=cmask)
                tl.store(PAGE2_PTR + dst_off, page_v, mask=cmask)
                tl.store(PAGE3_PTR + dst_off, page_v, mask=cmask)


def _glm53_flash_draft_inputs(batch, steps):
    from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

    seed = batch.spec_info
    slots = per_step_draft_out_cache_loc(batch.out_cache_loc, batch.batch_size, 1, steps)
    return seed.topk_index.reshape(-1), seed.hidden_states, *slots.unbind()[:-1]


def _can_bind_draft_seed(worker, batch, *, runner=None):
    """Bind only the exact read-only views staged by the host Draft runner."""
    runner = runner or getattr(worker, "cuda_graph_runner", None)
    buffers = getattr(runner, "buffers", None)
    rows, seed = batch.batch_size, batch.spec_info
    for name, field in (("topk_index", "topk_index"), ("hidden_states", "hidden_states"), ("dsa_seed_topk", "dsa_topk_indices")):
        buf, live = getattr(buffers, name, None), getattr(seed, field, None)
        if (
            not isinstance(buf, torch.Tensor) or not isinstance(live, torch.Tensor)
            or not buf.ndim or buf.shape[0] < rows or not buf.is_contiguous() or buf.storage_offset()
            or _view(buf[:rows]) != _view(live)
        ):
            return False
    return True


def _suffix_p2p_device(worker, hidden):
    if (
        getattr(hidden, "shape", None) == (16, 4096) and hidden.dtype == torch.bfloat16
        and hidden.device.type == "npu" and getattr(worker.draft_runner.model.lm_head, "tp_size", 1) == 8
    ):
        return hidden.device.index
    return None


def _prepare_glm53_flash_draft_collectives(worker, hidden, *, stepwise=False, suffix_device=None):
    from .glm53_flash_bridge import flash_p2p_policy
    from .glm53_flash_session import prepare_collectives
    from .glm53_flash_target_graph import LOCAL_TOP1_SHARD_WIDTH, local_top1_eligible

    model, rows = worker.draft_runner.model, hidden.shape[0]
    head = model.lm_head
    vocab_size = getattr(getattr(model, "logits_processor", None), "vocab_size", ModelArgsGLM5_3Flash.vocab_size)
    use_local_top1 = (
        not stepwise and draft_local_top1_enabled() and 1 <= rows <= MAX_SERVING_BATCH_SIZE
        and local_top1_eligible(getattr(head, "tp_size", 1), getattr(head, "num_embeddings_per_partition", 0),
                                vocab_size, LOCAL_TOP1_SHARD_WIDTH)
    )
    extra = (((1, 5 * rows), torch.bfloat16),) if use_local_top1 else ()
    return prepare_collectives(
        head, hidden, hidden.shape, hidden.dtype, hidden.dtype, role="Draft",
        include_gather=not stepwise and not use_local_top1, extra_gather_shapes=extra, p2p_policy=partial(flash_p2p_policy, suffix_device),
    )


class Glm53FlashDraftCarriedAttentionInputs:
    """Prepare per-step attention metadata for Draft Suffix using Draft Extend carried TopK seeds."""

    def __init__(self, worker, native_attention, *, native_dsa_type=None, fixed_page_table_type=None):
        self.worker, self.native_attention = worker, native_attention
        self.native_dsa_type, self.fixed_page_table_type = native_dsa_type, fixed_page_table_type
        self._static_query_lengths, self._fast_step_offsets = {}, {}

    def _fast_linear_decode_context(self, batch, backends, rows, device):
        mode = getattr(batch, "forward_mode", None)
        if (
            self.fixed_page_table_type is None or mode is None or not mode.is_decode()
            or getattr(batch, "spec_info", None) is None or getattr(batch, "attn_cp_metadata", None) is not None
            or any(type(b) is not self.fixed_page_table_type or getattr(b, "dense_mla_dcp_target", False)
                   or getattr(b, "use_quant_flash_attn", False) or getattr(b, "is_hybrid_swa", False)
                   or not isinstance(getattr(b, "speculative_step_id", None), int) for b in backends)
        ):
            return None
        first = backends[0]
        pool, page_size = getattr(first, "req_to_token_pool", None), getattr(first, "page_size", None)
        req_to_token = getattr(pool, "req_to_token", None)
        if req_to_token is None or not isinstance(page_size, int) or page_size <= 0 or any(b.req_to_token_pool is not pool or b.page_size != page_size for b in backends[1:]):
            return None
        req_pool_indices, seq_lens = getattr(batch, "req_pool_indices", None), getattr(batch, "seq_lens", None)
        if any(not isinstance(t, torch.Tensor) or t.shape != (rows,) or t.device != device for t in (req_pool_indices, seq_lens)):
            return None
        token_pages = req_to_token[:, ::page_size]
        if token_pages.ndim != 2 or not token_pages.shape[1] or token_pages.device != device:
            return None
        return token_pages, page_size, req_pool_indices, seq_lens, tuple(b.speculative_step_id + 1 for b in backends)

    def _fast_linear_decode_metadata(self, batch, backends, rows, device):
        if (ctx := self._fast_linear_decode_context(batch, backends, rows, device)) is None:
            return None
        token_pages, page_size, req_pool_indices, seq_lens, offsets = ctx
        pages = token_pages[req_pool_indices] // page_size
        pages = pages if pages.dtype == torch.int32 else pages.to(torch.int32)
        q_len = self._get_or_create_query_lengths(rows, device)
        if (step_offsets := self._fast_step_offsets.get((offsets, device))) is None:
            step_offsets = self._fast_step_offsets[(offsets, device)] = torch.tensor(offsets, device=device, dtype=torch.int32).unsqueeze(1)
        base_kv = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
        return tuple((pages, q_len, kv_len) for kv_len in (base_kv.unsqueeze(0) + step_offsets).unbind(0))

    def _get_or_create_query_lengths(self, rows, device):
        if (q_len := self._static_query_lengths.get((rows, device))) is None:
            q_len = self._static_query_lengths[(rows, device)] = torch.arange(1, rows + 1, device=device, dtype=torch.int32)
        return q_len

    def static_query_lengths(self, batch):
        return self._static_query_lengths.get((batch.batch_size, batch.positions.device))

    def accepts(self, batch, *, capture: bool = False):
        worker, rows = self.worker, batch.batch_size
        carry, slots = getattr(batch.spec_info, "dsa_topk_indices", None), batch.out_cache_loc
        width = ModelArgsGLM5_3Flash.index_topk + ModelArgsGLM5_3Flash.index_kpool - 1
        return (
            worker.index_share_for_mtp_iteration and (True if capture else bool(getattr(batch, "out_cache_loc_is_physical", False)))
            and slots is not None and slots.shape == (rows * worker.speculative_num_steps,)
            and slots.dtype in (torch.int32, torch.int64) and slots.device == batch.positions.device and slots.is_contiguous()
            and worker.seed_dsa_topk_from_draft_extend and carry is not None and carry.shape == (rows, width)
            and carry.dtype == torch.int32 and carry.device == slots.device and carry.is_contiguous()
            and not self.native_attention.should_run_indexer(carry)
        )

    def __call__(self, batch, *, capture: bool = False):
        if not self.accepts(batch, capture=capture):
            return None
        worker, rows, device = self.worker, batch.batch_size, batch.positions.device
        draft_backend = worker.draft_attn_backend
        backends = draft_backend.attn_backends[:worker.speculative_num_steps - 1]
        if not backends or len(backends) != worker.speculative_num_steps - 1 or any(getattr(b, "dsa_dcp_target", False) for b in backends):
            return None
        if (fast := self._fast_linear_decode_metadata(batch, backends, rows, device)) is not None:
            return fast
        draft_backend.init_forward_metadata(batch)
        mode, seq_lens = getattr(batch, "forward_mode", None), getattr(batch, "seq_lens", None)
        linear_decode = self.native_dsa_type is not None and mode is not None and mode.is_decode() and seq_lens is not None and seq_lens.shape == (rows,)
        metadata = []
        for backend in backends:
            native = backend.forward_metadata
            q_len = native.actual_seq_lengths_q
            if q_len is None or (linear_decode and type(backend) is self.native_dsa_type and q_len.shape == (rows,) and q_len.dtype == torch.int32 and q_len.device == device):
                q_len = self._get_or_create_query_lengths(rows, device)
            kv_len = native.actual_seq_lengths_kv if native.actual_seq_lengths_kv is not None else (native.seq_lens_cpu_int if native.seq_lens_cpu_int is not None else native.seq_lens)
            pages = native.block_tables
            if pages is None or pages.ndim != 2 or pages.shape[0] != rows or not pages.shape[1] or pages.dtype != torch.int32 or pages.device != device or q_len.shape != (rows,) or kv_len is None or kv_len.shape != (rows,):
                return None
            metadata.append((pages, q_len.to(device=device, dtype=torch.int32), kv_len.to(device=device, dtype=torch.int32)))
        return tuple(metadata)


def _assemble_glm53_flash_draft_components(outer, pool, attn_backend, rows: int, *, stepwise=False):
    from .glm53_flash_bridge import ReplicatedEmbedding
    from .glm53_flash_mtp import (
        Glm53FlashDraftAttention,
        Glm53FlashDraftDecoder,
        Glm53FlashDraftMLA,
        Glm53FlashDraftMLAProjections,
        glm53_flash_draft_capture_ops,
    )
    from .glm53_flash_target_graph import DraftLogits

    native = outer.model
    attention = native.decoder.self_attn
    projections = Glm53FlashDraftMLAProjections(attention)
    if getattr(attn_backend, "dsa_dcp_target", False) or getattr(pool, "dsa_kv_cache_store_fp8", False):
        raise ValueError("GLM-5.3-Flash Draft requires BF16 Native MLA with local context")
    latent, _ = pool.get_kv_buffer(attention.layer_id)
    if latent.ndim != 4 or latent.shape[1] != attn_backend.page_size:
        raise ValueError("GLM-5.3-Flash Draft KV view must match the Native DSA page size")
    mla = Glm53FlashDraftMLA(latent, attn_backend._a5_zero_rope(latent, (rows, projections.heads, 64)), attn_backend._a5_zero_rope(latent, (*latent.shape[:-1], 64)), scale=attention.scaling)
    decoder = Glm53FlashDraftDecoder.from_native(native, Glm53FlashDraftAttention(projections, mla), fuse_input_norm=projections.fuse_norm and projections.q_a_scale is not None)
    logits = None if stepwise else DraftLogits.from_native(
        outer, max_rows=MAX_SERVING_BATCH_SIZE, local_top1_enabled=draft_local_top1_enabled(),
        segmented_vocab_size=ModelArgsGLM5_3Flash.vocab_size,
    )
    embed = ReplicatedEmbedding(native.embed_tokens)
    return attention, projections, mla, decoder, logits, embed, glm53_flash_draft_capture_ops(rows)


class Glm53FlashDraftSuffixSession:
    """Single-bucket linear-chain Draft Suffix Blade session with entry NPUGraph staging cache."""

    def __init__(self, session, steps, attention_inputs, metadata_counts):
        self.session, self.steps = session, steps
        outputs = getattr(session, "outputs", None)
        self._token_buffers = self._allocate_tokens(outputs) if outputs else None
        self._token_index = 0
        self.attention_inputs, self.metadata_counts = attention_inputs, metadata_counts
        self._reported_replay = self._stage_graph_disabled = self._triton_stage_disabled = False
        self._fast_offset_scalars, self._stage_graphs, self._stage_warmup_sigs = {}, {}, set()

    @classmethod
    def capture(cls, batch, steps, *, embed, projection, decoder_step, logits, attention_inputs, borrowed, cache_writes, extra_native_ops=None, select_token=None, bind_seed=False):
        tokens, hidden, *slots = _glm53_flash_draft_inputs(batch, steps)
        metadata = attention_inputs(batch, capture=True)
        if steps < 2 or metadata is None or len(metadata) != len(slots) or not all(metadata) or not cache_writes:
            raise ValueError("GLM-5.3-Flash Draft suffix requires attention inputs and cache writes for its decoder")
        from .glm53_flash_ops import glm53_flash_default_native_ops

        session = capture_draft_suffix(
            embed, projection, decoder_step, logits, tokens, hidden, slots, step_inputs=metadata, borrowed=borrowed,
            cache_writes=cache_writes, extra_native_ops=extra_native_ops, default_native_ops=glm53_flash_default_native_ops(),
            select_token=select_token, carried_indices=batch.spec_info.dsa_topk_indices,
            static_query_lengths=attention_inputs.static_query_lengths(batch), bind_seed=bind_seed,
            share_pages=share_draft_pages_enabled(),
        )
        return cls(session, steps, attention_inputs, tuple(map(len, metadata)))

    @classmethod
    def capture_native_carried(cls, worker, batch, projection, *, runner=None, tuning_enabled):
        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import AscendDSAAttnBackend

        dr = worker.draft_runner
        attention, projections, mla, decoder, logits, embed, operators = _assemble_glm53_flash_draft_components(
            dr.model, dr.token_to_kv_pool, worker.draft_attn_backend.attn_backends[0], batch.batch_size,
        )
        from .glm53_flash_cache import DraftCacheGuard

        guard = DraftCacheGuard(dr.token_to_kv_pool, attention.layer_id, mla.latent)
        unit = cls.capture(
            batch, worker.speculative_num_steps, embed=embed, projection=projection, decoder_step=decoder, logits=logits,
            attention_inputs=Glm53FlashDraftCarriedAttentionInputs(worker, attention, native_dsa_type=AscendDSAAttnBackend if tuning_enabled else None, fixed_page_table_type=AscendDSAAttnBackend),
            borrowed=(*embed.borrowed, *projection.borrowed, *projections.borrowed, *mla.borrowed, *decoder.borrowed, *logits.borrowed),
            cache_writes=mla.cache_writes, extra_native_ops=operators, select_token=logits.select,
            bind_seed=_can_bind_draft_seed(worker, batch, runner=runner),
        )

        unit.cache_guard = guard
        return unit

    def inputs(self, batch):
        if (metadata := self.attention_inputs(batch)) is None or tuple(map(len, metadata)) != self.metadata_counts:
            return None
        inputs = (*_glm53_flash_draft_inputs(batch, self.steps), *chain.from_iterable(metadata), batch.spec_info.dsa_topk_indices)
        return inputs if self.session.accepts(*inputs) else None

    def verify_seed(self, batch):
        if 0 in self.session.bound_inputs:
            seed = batch.spec_info
            ids = getattr(seed, "topk_index", None)
            self.session.verify_bound(0, ids.reshape(-1) if isinstance(ids, torch.Tensor) else None)
            self.session.verify_bound(1, getattr(seed, "hidden_states", None))
            self.session.verify_bound(len(self.session.inputs) - 1, getattr(seed, "dsa_topk_indices", None))

    def fast_stage_plan(self, batch, *, capture: bool = False):
        self.verify_seed(batch)
        inner_steps, targets = self.steps - 1, self.session.inputs
        if inner_steps <= 0 or self.metadata_counts != (3,) * inner_steps or len(targets) != 3 + 4 * inner_steps or not self.attention_inputs.accepts(batch, capture=capture):
            return None
        attn_in, rows, device = self.attention_inputs, batch.batch_size, batch.positions.device
        backends = attn_in.worker.draft_attn_backend.attn_backends[:inner_steps]
        if len(backends) != inner_steps or any(getattr(b, "dsa_dcp_target", False) for b in backends) or (ctx := attn_in._fast_linear_decode_context(batch, backends, rows, device)) is None:
            return None
        token_pages, page_size, req_pool_indices, seq_lens, offsets = ctx
        seed, bucket_rows = batch.spec_info, targets[0].shape[0]
        tokens, hidden, out_cache_loc, carry = seed.topk_index.reshape(-1), seed.hidden_states, batch.out_cache_loc, seed.dsa_topk_indices
        if rows != bucket_rows:
            return None
        if (
            (tokens.shape, tokens.dtype, tokens.device) != ((rows,), targets[0].dtype, targets[0].device)
            or (hidden.shape, hidden.dtype, hidden.device) != ((rows, targets[1].shape[1]), targets[1].dtype, targets[1].device)
            or (carry.shape, carry.dtype, carry.device) != ((rows, targets[-1].shape[1]), targets[-1].dtype, targets[-1].device)
            or out_cache_loc.dtype not in (torch.int32, torch.int64) or targets[2].dtype not in (torch.int32, torch.int64) or out_cache_loc.device != targets[2].device
            or (q_len := attn_in._static_query_lengths.get((bucket_rows, device))) is None
        ):
            return None
        page_shape = (bucket_rows, token_pages.shape[1])
        for s in range(inner_steps):
            base = 2 + inner_steps + 3 * s
            slot_t, page_t, q_t, kv_t = targets[2 + s], targets[base], targets[base + 1], targets[base + 2]
            if (
                slot_t.shape != (bucket_rows,) or page_t.shape != page_shape or page_t.dtype != torch.int32 or page_t.device != device
                or kv_t.shape != (bucket_rows,) or kv_t.dtype != torch.int32 or kv_t.device != device
            ):
                return None
            self.session.verify_bound(base + 1, q_len)
            if q_t is not q_len and (q_len.shape, q_len.dtype, q_len.device) != (q_t.shape, q_t.dtype, q_t.device):
                return None
        return (rows, bucket_rows, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len)

    def _stage_seed_and_tail(self, tokens, hidden, q_len, carry, inner_steps):
        targets, bound = self.session.inputs, self.session.bound_inputs
        for idx, src in enumerate((tokens, hidden)):
            if idx not in bound and src is not targets[idx]:
                copy_into(targets[idx], src, str(idx), prefix="Draft seed")
        for s in range(inner_steps):
            if (q_idx := 2 + inner_steps + 3 * s + 1) not in bound:
                targets[q_idx].copy_(q_len)
        if (carry_idx := len(targets) - 1) not in bound:
            targets[carry_idx].copy_(carry)

    def _stage_fast_eager(self, plan):
        from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

        rows, _, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len = plan
        inner_steps, targets, bound = self.steps - 1, self.session.inputs, self.session.bound_inputs
        self._stage_seed_and_tail(tokens, hidden, q_len, carry, inner_steps)
        slots = per_step_draft_out_cache_loc(out_cache_loc, rows, 1, self.steps)
        for s in range(inner_steps):
            if (2 + s) not in bound:
                targets[2 + s].copy_(slots[s])
        pages_src = torch.index_select(token_pages, 0, req_pool_indices) // page_size
        pages_src = pages_src if pages_src.dtype == torch.int32 else pages_src.to(torch.int32)
        first_page_dst = targets[2 + inner_steps]
        if (2 + inner_steps) not in bound:
            first_page_dst.copy_(pages_src)
        if not self.session.input_aliases:
            for s in range(1, inner_steps):
                if (p_idx := 2 + inner_steps + 3 * s) not in bound:
                    targets[p_idx].copy_(first_page_dst)
        if (offset_tensors := self._fast_offset_scalars.get((offsets, device))) is None:
            offset_tensors = self._fast_offset_scalars[(offsets, device)] = tuple(torch.tensor((off,), device=device, dtype=torch.int32) for off in offsets)
        base_kv = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
        for s in range(inner_steps):
            if (kv_idx := 2 + inner_steps + 3 * s + 2) not in bound:
                torch.add(base_kv, offset_tensors[s], out=targets[kv_idx])

    def _try_stage_fast_triton(self, plan, *, warmup: bool = False) -> bool:
        if triton is None or self._triton_stage_disabled or not isinstance(plan, tuple) or len(plan) != 13:
            return False
        rows, bucket_rows, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len = plan
        inner_steps, targets, bound = self.steps - 1, self.session.inputs, self.session.bound_inputs
        if inner_steps != 4 or len(offsets) != 4 or device.type != "npu" or rows != bucket_rows or page_size <= 0:
            return False
        max_req_rows, page_cols = int(token_pages.shape[0]), int(token_pages.shape[1])
        stride0, stride1 = int(token_pages.stride(0)), int(token_pages.stride(1))
        int_types = (torch.int32, torch.int64)
        if (
            not (0 < max_req_rows <= _MAX_I32 and 0 < page_cols <= 4096 and 0 < stride0 <= _MAX_I32 and 0 < stride1 <= _MAX_I32)
            or any(t.dtype not in int_types for t in (token_pages, req_pool_indices, seq_lens, out_cache_loc))
        ):
            return False
        slot_dsts = tuple(targets[2 + s] for s in range(4))
        page_dsts = tuple(targets[2 + inner_steps + 3 * s] for s in range(4))
        kv_dsts = tuple(targets[2 + inner_steps + 3 * s + 2] for s in range(4))
        triton_indices = (*(2 + s for s in range(4)), *(2 + inner_steps + 3 * s for s in range(4)), *(2 + inner_steps + 3 * s + 2 for s in range(4)))
        slot_dtype = slot_dsts[0].dtype
        if (
            any(idx in bound for idx in triton_indices) or slot_dtype not in int_types
            or any(t.dtype != slot_dtype for t in slot_dsts[1:])
            or any(not t.is_contiguous() for t in (req_pool_indices, seq_lens, out_cache_loc, *slot_dsts, *page_dsts, *kv_dsts))
        ):
            return False
        try:
            launcher = partial(_stage_draft_suffix_4step_kernel.warmup, grid=(rows,)) if warmup else _stage_draft_suffix_4step_kernel[(rows,)]
            launcher(
                token_pages, req_pool_indices, seq_lens, out_cache_loc, *slot_dsts, *page_dsts, *kv_dsts,
                stride0, stride1, max_req_rows, *(int(offsets[s]) for s in range(4)),
                page_cols, int(page_size), int(self.steps), min(_next_pow2(page_cols), 256),
                slot_dtype == torch.int64, bool(self.session.input_aliases),
            )
        except Exception as exc:  # noqa: BLE001 - fall back to eager staging without failing the round.
            logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix Triton staging disabled: %s", exc)
            self._triton_stage_disabled = True
            return False
        if not warmup:
            self._stage_seed_and_tail(tokens, hidden, q_len, carry, 4)
        return True

    def _stage_fast_body(self, plan):
        if not self._try_stage_fast_triton(plan):
            self._stage_fast_eager(plan)

    def warmup_triton_stage(self, batch) -> bool:
        """AOT-compile the Draft 4-step Triton staging kernel during startup capture."""
        try:
            plan = self.fast_stage_plan(batch, capture=True)
            return False if plan is None else self._try_stage_fast_triton(plan, warmup=True)
        except Exception as exc:  # noqa: BLE001 - warmup failure must not interrupt capture.
            logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix Triton warmup disabled: %s", exc)
            self._triton_stage_disabled = True
            return False

    def _log_first_replay(self, rows: int) -> None:
        if not self._reported_replay:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix first replay queued rows=%d draft_tokens=%d graph_decoder_steps=%d seeded_index_share=True rank=%d", rows, self.steps, self.steps - 1, rank)
            self._reported_replay = True

    def _stage_signature(self, plan):
        rows, bucket_rows, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len = plan
        if device.type != "npu" or not hasattr(torch, "npu") or not hasattr(torch.npu, "NPUGraph"):
            return None
        if (capturing := getattr(torch.npu, "is_current_stream_capturing", None)) is not None and capturing():
            return None
        tensors = (token_pages, req_pool_indices, seq_lens, tokens, hidden, out_cache_loc, carry, q_len)
        return (torch.npu.current_stream(device).npu_stream, rows, bucket_rows, page_size, offsets, tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors))

    def _stage_fast(self, plan):
        if not self._stage_graph_disabled and not self._stage_graphs and len(self._stage_warmup_sigs) >= 8:
            # Eight distinct signatures without a repeat: keep staging, stop probing addresses.
            self._stage_graph_disabled = True
            self._stage_warmup_sigs.clear()
        if not self._stage_graph_disabled and (sig := self._stage_signature(plan)) is not None:
            if (graph := self._stage_graphs.get(sig)) is not None:
                graph.replay(); return
            if sig in self._stage_warmup_sigs and len(self._stage_graphs) < 4:
                try:
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        self._stage_fast_body(plan)
                    graph.replay()
                    self._stage_graphs[sig] = graph
                    return
                except Exception as exc:
                    logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix staging NPUGraph disabled: %s", exc)
                    self._stage_graphs.clear(); self._stage_warmup_sigs.clear(); self._stage_graph_disabled = True
            elif len(self._stage_warmup_sigs) < 8:
                self._stage_fast_body(plan); self._stage_warmup_sigs.add(sig); return
        self._stage_fast_body(plan)

    @staticmethod
    def _allocate_tokens(result):
        first = result[0]
        shape = (first.shape[0], len(result), *first.shape[1:])
        return first.new_empty(shape), first.new_empty(shape)

    def _stack_tokens(self, result):
        # Stack directly into alternating buffers. Backend.copy_output would copy the stack again.
        first = result[0]
        shape = (first.shape[0], len(result), *first.shape[1:])
        if self._token_buffers is None:
            self._token_buffers = self._allocate_tokens(result)
        out = self._token_buffers[self._token_index]
        if out.shape != shape or out.dtype != first.dtype or out.device != first.device:
            raise RuntimeError("Draft token output changed, rebuild the suffix session")
        torch.stack(result, dim=1, out=out)
        self._token_index ^= 1
        return out

    def replay_staged(self):
        tokens = self._stack_tokens(self.session.replay_staged())
        self._log_first_replay(tokens.shape[0])
        return tokens

    def close(self):
        if (device := self.session.inputs[0].device).type == "npu":
            torch.npu.synchronize(device)
        self._stage_graphs.clear()
        self._stage_warmup_sigs.clear()
        self._token_buffers = None
        self.session.close()


def _draft_worker_spec_ok(worker) -> bool:
    steps = getattr(worker, "speculative_num_steps", 0)
    return getattr(worker, "topk", None) == 1 and 2 <= steps <= 7 and getattr(worker, "speculative_num_draft_tokens", 0) == steps + 1 and getattr(worker, "hot_token_id", None) is None


def _host_staged_tensor(src, buf, size: int, *, cache_loc=False):
    if src is buf and isinstance(src, torch.Tensor):
        return src if src.ndim and src.shape[0] == size else None
    if (
        not isinstance(src, torch.Tensor) or not isinstance(buf, torch.Tensor)
        or src.ndim == 0 or buf.ndim == 0 or src.shape[0] != size or buf.shape[0] < size
        or buf.device != src.device or buf.shape[1:] != src.shape[1:]
    ):
        return None
    # The host runner has already copied live INT64 cache slots into its INT32 buffer.
    if src.dtype != buf.dtype and not (
        cache_loc and src.dtype == torch.int64 and buf.dtype == torch.int32
        and src.shape == (size,) and buf.ndim == 1 and src.is_contiguous()
        and buf.is_contiguous() and buf.storage_offset() == 0
    ):
        return None
    if _storage(src) == _storage(buf):
        exact_prefix = src.dtype == buf.dtype and src.storage_offset() == buf.storage_offset() and src.stride() == buf.stride()
        return src if exact_prefix else None
    return buf[:size]


def _host_staged_draft_batch(runner, static_forward_batch, live_rows: int, bucket_rows: int, *, steps: int = 0):
    """Build a read-only static-address view reusing host EAGLEDraftCudaGraphRunner staging buffers."""
    buffers, seed = getattr(runner, "buffers", None), getattr(static_forward_batch, "spec_info", None)
    if buffers is None or seed is None or static_forward_batch.batch_size != bucket_rows or live_rows != bucket_rows or live_rows <= 0 or getattr(static_forward_batch, "num_padding", 0):
        return None
    spec_bufs = tuple(getattr(buffers, n, None) for n in ("topk_index", "hidden_states", "dsa_seed_topk"))
    eff_steps = steps if steps > 0 else int(getattr(runner, "speculative_num_steps", 0))
    if eff_steps <= 0:
        return None
    topk = _host_staged_tensor(getattr(seed, "topk_index", None), spec_bufs[0], bucket_rows)
    hidden = _host_staged_tensor(getattr(seed, "hidden_states", None), spec_bufs[1], bucket_rows)
    indices = _host_staged_tensor(getattr(seed, "dsa_topk_indices", None), spec_bufs[2], bucket_rows)
    if topk is None or hidden is None or indices is None:
        return None
    batch_fields = (("seq_lens", bucket_rows), ("req_pool_indices", bucket_rows), ("positions", bucket_rows), ("out_cache_loc", bucket_rows * eff_steps))
    batch_vals, unchanged = {}, True
    for attr, size in batch_fields:
        src = getattr(static_forward_batch, attr, None)
        value = _host_staged_tensor(src, getattr(buffers, attr, None), size, cache_loc=attr == "out_cache_loc")
        if value is None:
            return None
        batch_vals[attr] = value
        unchanged = unchanged and value is src
    if (
        unchanged and getattr(static_forward_batch, "num_padding", 0) == 0
        and topk is seed.topk_index and hidden is seed.hidden_states and indices is seed.dsa_topk_indices
    ):
        return static_forward_batch
    staged_spec = SimpleNamespace(topk_index=topk, hidden_states=hidden, dsa_topk_indices=indices)
    return SimpleNamespace(**{**vars(static_forward_batch), **batch_vals, "spec_info": staged_spec, "num_padding": 0})


@contextmanager
def _draft_capture_scope(suffix_device=None):
    with use_flash_prepared_collectives(suffix_device), torch.no_grad():
        yield


def _record_draft(binding, capture, mode):
    from sgl_npu_mega.integration.routing import TargetRoute

    bridge = binding.bridge
    with bridge.stage_capture_batch(capture, mode=mode, steps=binding.steps, borrow_kv=None) as prepared:
        record = bridge.make_capture_recorder(
            binding.runtime, prepared, mode=mode, variant=TargetRoute.GENERIC, steps=binding.steps,
        )
        return record()


class Glm53FlashDraftDecodeStrategy(FlashGraphStrategy):
    """GLM-5.3-Flash Draft Suffix startup pre-capture and replay strategy hosted by ``MegaGraphBackend``."""

    def __init__(self, projection, npu_binding=None):
        self._projection, self._npu_binding = projection, npu_binding
        self._owned_keys = set()

    def _can_precapture(self, worker, batch, shape_key) -> bool:
        if self._projection is None or worker is None or batch is None or shape_key is None:
            return False
        variant = getattr(shape_key, "variant_label", None)
        try:
            from sglang.srt.speculative.spec_info import get_spec

            rej = bool(get_spec().speculative_use_rejection_sampling)
        except (ImportError, AttributeError, RuntimeError):
            rej = None
        if (rej is True and variant != "greedy") or (rej is False and variant is not None) or variant not in (None, "greedy"):
            return False
        bucket_size, rows = getattr(shape_key, "size", None), getattr(batch, "batch_size", 0)
        if (isinstance(bucket_size, int) and bucket_size > 0 and rows != bucket_size) or not 1 <= rows <= MAX_SERVING_BATCH_SIZE:
            return False
        if not _draft_worker_spec_ok(worker) or not getattr(worker, "seed_dsa_topk_from_draft_extend", False):
            return False
        hidden = getattr(getattr(batch, "spec_info", None), "hidden_states", None)
        if hidden is None or getattr(getattr(hidden, "device", None), "type", None) != "npu" or getattr(hidden, "shape", None) != (rows, ModelArgsGLM5_3Flash.hidden_size) or getattr(hidden, "dtype", None) != torch.bfloat16:
            return False
        attn = getattr(getattr(getattr(getattr(worker.draft_runner, "model", None), "model", None), "decoder", None), "self_attn", None)
        return attn is not None and Glm53FlashDraftCarriedAttentionInputs(worker, attn).accepts(batch, capture=True)

    def _evict_suffix(self, backend, shape_key, *, keep=None):
        sessions = getattr(backend, "_sessions", None)
        previous = sessions.get(shape_key) if (sessions is not None and shape_key in self._owned_keys) else None
        if previous is not None and previous is not keep:
            if (device_mod := getattr(backend, "_device_module", None)) is not None and callable(getattr(device_mod, "synchronize", None)):
                device_mod.synchronize()
            previous.close()
        if previous is not None:
            del sessions[shape_key]
        self._owned_keys.discard(shape_key)

    def capture_one(self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        runner = getattr(backend, "_decode_runner", None)
        worker = getattr(runner, "eagle_worker", None)
        from sgl_npu_mega.integration.graph_backend import capture_draft_batch

        batch = capture_draft_batch(
            runner, partial(backend.capture_native, shape_key, forward_fn, capture_inputs, post_warmup_hook), capture_inputs,
        )
        if all_admit(self._can_precapture(worker, batch, shape_key)):
            self._capture_suffix(backend, runner, worker, shape_key, batch, post_warmup_hook=post_warmup_hook)
        else:
            self._evict_suffix(backend, shape_key)

    def _capture_suffix(self, backend, runner, worker, shape_key, batch, *, post_warmup_hook=None):
        import torch.distributed as dist
        from bladert.graph.capture import UnsupportedNativeCapture

        from sgl_npu_mega.integration.graph_backend import warmup_config

        from .glm53_flash_session import _static_tuning_config, capture_phase, publish_session, run_static_tuning

        started = perf_counter()
        dev_mod = getattr(backend, "_device_module", None)
        mem_before = dev_mod.memory_allocated() if callable(getattr(dev_mod, "memory_allocated", None)) else 0
        unit = fatal_error = None
        ready = tuning_enabled = False
        hidden = batch.spec_info.hidden_states
        suffix_device = _suffix_p2p_device(worker, hidden)
        if _prepare_glm53_flash_draft_collectives(worker, hidden, suffix_device=suffix_device):
            # The switch also selects the Draft query-length binding before capture.
            tuning_enabled = all_admit(_static_tuning_config(static_tuning_enabled, all_admit))
            try:
                from .glm53_flash_bridge import DraftCapture

                unit = _record_draft(
                    self._npu_binding, DraftCapture(runner, batch, suffix_device, tuning_enabled), "draft_decode",
                )
                ready = unit is not None and unit.steps == worker.speculative_num_steps
            except (UnsupportedNativeCapture, AttributeError, ImportError, NotImplementedError, ValueError, RuntimeError) as exc:
                logger.warning("[sgl_npu_mega] GLM-5.3-Flash Draft suffix startup pre-capture declined shape=%s: %s", shape_key, exc, exc_info=isinstance(exc, UnsupportedNativeCapture))
            except Exception as exc:
                fatal_error = exc
        if not all_admit(fatal_error is None):
            self._evict_suffix(backend, shape_key, keep=unit)
            if unit is not None:
                unit.close()
            raise RuntimeError(f"GLM-5.3-Flash Draft suffix capture failed on a TP rank for {shape_key}") from fatal_error
        admitted = all_admit(ready)
        self._evict_suffix(backend, shape_key, keep=unit)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if admitted:
            with publish_session(backend, shape_key, unit, self._owned_keys, unit.close, all_admit):
                with capture_phase(all_admit, "Draft warmup"):
                    if warmup_config()[0] and hasattr(unit, "warmup_triton_stage"):
                        unit.warmup_triton_stage(batch)
                if run_static_tuning(shape_key, unit.session.runtime, enabled=tuning_enabled, post_warmup_hook=post_warmup_hook, tag="Draft"):
                    logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix static tuning completed shape=%s rank=%d", shape_key, rank)
        elif unit is not None:
            unit.close()
        mem_after = dev_mod.memory_allocated() if callable(getattr(dev_mod, "memory_allocated", None)) else mem_before
        logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix pre-captured shape=%s rank=%d admitted=%s capture_ms=%.1f mem_delta_mb=%.1f", shape_key, rank, admitted, (perf_counter() - started) * 1000.0, (mem_after - mem_before) / (1024 * 1024))
        if getattr(self._npu_binding, "audit", None):
            rt = getattr(getattr(unit, "session", None), "runtime", None) if unit is not None else None
            write_json_binding(self._npu_binding, {
                "route": "draft_decode", "shape_key": repr(shape_key), "admitted": admitted,
                "graph_id": getattr(rt, "graph_id", None), "compiled_nodes": len(getattr(rt, "op_names", ())) if rt is not None else 0,
            }, suffix="-draft_decode", shape_key=shape_key)

    def can_run(self, backend, forward_batch, shape_key):
        return backend.can_run_native(forward_batch, shape_key)

    def prepare_fused(self, runner, shape_key, batch, suffix):
        """Check host-staged addresses after SGLang has populated its replay buffers."""
        binding = self._npu_binding
        error = vars(batch).pop("_npu_mk_draft_error", None) if batch is not None else None
        prepared = None
        try:
            if suffix is not None and error is None:
                prepared = self._prepare_local(runner, shape_key, batch, suffix)
        except Exception as exc:
            error = exc
        if not admit_replay(binding.vote_mode, prepared is not None, error, required=suffix is not None):
            binding.hit("host_draft_decode", shape=shape_key)
            return None
        return prepared

    def _prepare_local(self, runner, shape_key, batch, suffix):
        binding, worker = self._npu_binding, runner.eagle_worker
        rows = batch.batch_size
        parents = getattr(worker, "_topk1_parents_prealloc", None)
        scores = getattr(worker, "_topk1_score_indices_prealloc", None)
        ready = (
            rows == runner.raw_bs == getattr(shape_key, "size", shape_key)
            and not getattr(batch, "num_padding", 0)
            and _draft_worker_spec_ok(worker) and worker.seed_dsa_topk_from_draft_extend
            and parents is not None and scores is not None and rows <= min(len(parents), len(scores))
        )
        if not ready:
            return None
        suffix.cache_guard.verify(worker.draft_runner.token_to_kv_pool)
        staged = _host_staged_draft_batch(runner, batch, rows, rows, steps=binding.steps)
        if staged is not None:
            batch = staged
        plan = suffix.fast_stage_plan(batch)
        if plan is not None:
            suffix._stage_fast(plan)
        elif _inputs_ready(worker, batch) and (inputs := suffix.inputs(batch)) is not None:
            suffix.session.stage(*inputs)
        else:
            return None
        return suffix

    def cleanup(self, backend):
        self.close_sessions(backend, backend._sessions, lambda unit: unit.close(), owned_keys=self._owned_keys)


class Glm53FlashDraftStepStrategy(FlashGraphStrategy):
    """Replay one static NextN forward per iteration of SGLang's EAGLE loop."""

    def __init__(self, projection, binding):
        self.projection, self.binding = projection, binding
        self._planner = None

    def _plan(self, runner, key, batch, *, capture=False):
        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import AscendDSAAttnBackend

        from sgl_npu_mega.integration.policy import window_fits

        worker, steps = runner.eagle_worker, self.binding.steps
        rows = getattr(batch, "batch_size", 0)
        if (
            not _draft_worker_spec_ok(worker) or worker.speculative_num_steps != steps
            or not 1 <= rows <= MAX_SERVING_BATCH_SIZE or rows != getattr(key, "size", key)
            or self.binding.pd_decode or getattr(worker.draft_runner, "canary_manager", None) is not None
            or not batch.forward_mode.is_decode() or getattr(batch, "num_padding", 0)
            or any(getattr(batch, name, None) is not None for name in ("input_embeds", "mm_input_embeds", "replace_embeds"))
        ):
            return None
        seed, dr = batch.spec_info, worker.draft_runner
        ids, hidden = seed.topk_index, seed.hidden_states
        if (
            ids.shape != (rows, 1) or ids.dtype != torch.int64 or ids.device != hidden.device
            or hidden.shape != (rows, ModelArgsGLM5_3Flash.hidden_size) or hidden.dtype != torch.bfloat16
            or any(t.shape != (rows,) or t.device != hidden.device or t.dtype not in (torch.int32, torch.int64)
                   for t in (batch.positions, batch.req_pool_indices, batch.seq_lens))
        ):
            return None
        backends = worker.draft_attn_backend.attn_backends[:steps - 1]
        if len(backends) != steps - 1 or any(
            b.token_to_kv_pool is not dr.token_to_kv_pool or b.speculative_step_id != i
            or b.page_size not in (128, self.binding.constraints.page_size) or getattr(b, "dsa_dcp_target", False)
            for i, b in enumerate(backends)
        ):
            return None
        table = backends[0].req_to_token_pool.req_to_token
        if table.ndim != 2 or not table.shape[0] or table.dtype not in (torch.int32, torch.int64):
            return None
        limit = min(self.binding.constraints.max_window or table.shape[1], table.shape[1])
        if not capture and (
            len(batch.seq_lens_cpu) != rows
            or not window_fits(batch, steps - 1, positive=True, max_window=limit)
            or seed.topk_p.shape != (rows, 1) or seed.topk_p.device != hidden.device
        ):
            return None
        attention = dr.model.model.decoder.self_attn
        if self._planner is None:
            self._planner = Glm53FlashDraftCarriedAttentionInputs(worker, attention, fixed_page_table_type=AscendDSAAttnBackend)
        planner = self._planner
        if planner.worker is not worker or planner.native_attention is not attention or not planner.accepts(batch, capture=capture):
            return None
        # Never re-plan the native graph's metadata. It must remain usable on a TP decline.
        metadata = planner._fast_linear_decode_metadata(batch, backends, rows, hidden.device)
        if metadata is None:
            return None
        # The NPU graph runner captures int32 slots, while live EAGLE writes can be int64.
        return backends, metadata, batch.out_cache_loc.long()

    def _capture(self, worker, batch, plan):
        from .glm53_flash_cache import DraftCacheGuard
        from .glm53_flash_ops import glm53_flash_default_native_ops
        from .glm53_flash_session import capture_static_session

        dr, rows, seed = worker.draft_runner, batch.batch_size, batch.spec_info
        backends, metadata, slots = plan
        attention, projections, mla, decoder, _, embed, ops = _assemble_glm53_flash_draft_components(
            dr.model, dr.token_to_kv_pool, backends[0], rows, stepwise=True,
        )
        guard = DraftCacheGuard(dr.token_to_kv_pool, attention.layer_id, mla.latent)
        projection = self.projection

        def forward(_capture, ids, previous, slots, pages, query_lengths, kv_lengths, carry):
            hidden = decoder(projection(embed(ids), previous), slots, pages, query_lengths, kv_lengths, carry)
            return (hidden,)

        session = capture_static_session(
            forward, (seed.topk_index.reshape(-1), seed.hidden_states, slots[:rows], *metadata[0], seed.dsa_topk_indices),
            borrowed=(*embed.borrowed, *projection.borrowed, *projections.borrowed, *mla.borrowed, *decoder.borrowed),
            required_writes=mla.cache_writes, extra_native_ops=ops, default_native_ops=glm53_flash_default_native_ops(),
            bound_inputs=(4,), static_fusion=True,
        )
        return session, guard

    def capture_one(self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        started = perf_counter()
        device = backend._device_module
        before = device.memory_allocated()
        try:
            self._capture_step(backend, shape_key, forward_fn, capture_inputs, post_warmup_hook)
        finally:
            import torch.distributed as dist

            after = device.memory_allocated()
            delta = (after - before) / (1024 * 1024) if isinstance(after, int) and isinstance(before, int) else 0.0
            logger.info(
                "[sgl_npu_mega] GLM-5.3-Flash Draft step shape=%s rank=%d admitted=%s capture_ms=%.1f mem_delta_mb=%.1f",
                shape_key, dist.get_rank() if dist.is_initialized() else 0, shape_key in backend._step_sessions,
                (perf_counter() - started) * 1000.0, delta,
            )

    def _capture_step(self, backend, shape_key, forward_fn, capture_inputs, post_warmup_hook):
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_session import capture_phase, run_static_tuning

        runner = backend._decode_runner
        from sgl_npu_mega.integration.graph_backend import capture_draft_batch

        capture_inputs = capture_draft_batch(
            runner, partial(backend.capture_native, shape_key, forward_fn, capture_inputs, post_warmup_hook), capture_inputs,
        )
        self._evict(backend, shape_key)
        try:
            plan = self._plan(runner, shape_key, capture_inputs, capture=True)
        except (AttributeError, ImportError, LookupError, TypeError, ValueError, RuntimeError):
            plan = None
        if not all_admit(plan is not None):
            return
        worker = runner.eagle_worker
        if not _prepare_glm53_flash_draft_collectives(worker, capture_inputs.spec_info.hidden_states, stepwise=True):
            return
        unit = fatal = None
        try:
            from .glm53_flash_bridge import DraftCapture

            capture = DraftCapture(runner, capture_inputs, step_plan=plan, step_recorder=self._capture)
            unit = _record_draft(self.binding, capture, "draft_decode_step")
        except (UnsupportedNativeCapture, AttributeError, ImportError, NotImplementedError, ValueError, RuntimeError) as exc:
            logger.warning("[sgl_npu_mega] GLM-5.3-Flash Draft step capture declined for %s: %s", shape_key, exc)
        except Exception as exc:
            fatal = exc
        try:
            if not all_admit(fatal is None):
                raise RuntimeError(f"GLM-5.3-Flash Draft step capture failed on a TP rank for {shape_key}") from fatal
            if not all_admit(unit is not None):
                return
            with capture_phase(all_admit, "Draft step publication"):
                run_static_tuning(shape_key, unit[0].runtime, enabled=static_tuning_enabled, post_warmup_hook=post_warmup_hook, tag="Draft step")
            backend._step_sessions[shape_key] = unit
            unit = None
            self.binding.hit("capture_draft_decode_step", shape=shape_key)
        finally:
            if unit is not None:
                backend._device_module.synchronize()
                unit[0].close()

    def can_run(self, backend, forward_batch, shape_key):
        return backend.can_run_native(forward_batch, shape_key)

    def prepare_step(self, runner, shape_key, batch, unit):
        """Validate each local view before the common round admission vote."""
        session, guard = unit
        guard.verify(runner.eagle_worker.draft_runner.token_to_kv_pool)
        try:
            plan = self._plan(runner, shape_key, batch)
            if plan is not None:
                backends, metadata, slots = plan
                # Logical page size stays 512. DSA can bind a compressed 128-token view.
                if backends[0].page_size != guard.page_size:
                    return None
                seed = batch.spec_info
                if all(session.accepts(
                    seed.topk_index.reshape(-1), seed.hidden_states, slots[:batch.batch_size],
                    *step, seed.dsa_topk_indices,
                ) for step in metadata):
                    return session, backends, metadata, shape_key
        except AddressChangedError:
            raise
        except (AttributeError, ImportError, LookupError, TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _evict(backend, key):
        if (unit := backend._step_sessions.get(key)) is not None:
            backend._device_module.synchronize()
            unit[0].close()
            del backend._step_sessions[key]

    def cleanup(self, backend):
        self._planner = None
        self.close_sessions(backend, backend._step_sessions, lambda unit: unit[0].close())


def _inputs_ready(worker, forward_batch):
    steps, rows = worker.speculative_num_steps, forward_batch.batch_size
    seed, slots, positions = forward_batch.spec_info, forward_batch.out_cache_loc, forward_batch.positions
    return (
        seed is not None and seed.topk_index is not None and seed.topk_index.shape == (rows, 1)
        and seed.hidden_states is not None and seed.hidden_states.shape[0] == rows
        and slots is not None and slots.shape == (rows * steps,) and positions is not None and positions.shape == (rows,)
    )


def replay_draft(unit, batch, *, mode, steps, copy_output):
    if mode == "draft_decode":
        tokens = unit.replay_staged()
        if tokens.shape != (batch.batch_size, steps):
            raise RuntimeError("GLM-5.3-Flash Draft returned a non-linear candidate chain")
        return tokens

    from sglang.srt.model_executor.forward_context import get_attn_backend

    session, backends, metadata, key = unit
    attention = get_attn_backend()
    index = attention.speculative_step_id
    if not 0 <= index < len(backends) or backends[index] is not attention:
        raise RuntimeError("GLM-5.3-Flash Draft attention backend changed during the round")
    (hidden,) = session.replay(
        batch.input_ids.long(), batch.spec_info.hidden_states, batch.out_cache_loc.long(),
        *metadata[index], batch.spec_info.dsa_topk_indices,
    )
    return copy_output((key, "step_hidden"), hidden)
