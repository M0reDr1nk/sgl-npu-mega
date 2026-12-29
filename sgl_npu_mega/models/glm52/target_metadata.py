"""Stage one packed target batch directly into the captured input buffers."""

import triton
import triton.language as tl


@triton.jit
def _stage_target(  # pylint: disable=invalid-name
    IDS, POS, SLOTS, REQS, REQ_TABLE, ROPE, INDEX_ROPE,
    OUT_IDS, OUT_POS, OUT_SLOTS, OUT_PAGES, OUT_KV_LEN, OUT_Q_LEN,
    OUT_COS, OUT_SIN, OUT_INDEX_COS, OUT_INDEX_SIN, OUT_SHORT_INDICES,
    HIDDEN, OUT_HIDDEN,
    RAW_BATCH,
    BATCH: tl.constexpr, ROWS: tl.constexpr, BLOCK_ROWS: tl.constexpr, SHORT_INDICES: tl.constexpr,
    POS_STRIDE: tl.constexpr, IDS_STRIDE: tl.constexpr,
    SLOTS_STRIDE: tl.constexpr, REQS_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr, TABLE_COL_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_SHIFT: tl.constexpr,
    ROPE_ROW_STRIDE: tl.constexpr, ROPE_COL_STRIDE: tl.constexpr,
    SPLIT_HALF: tl.constexpr, INDEX_ROW_STRIDE: tl.constexpr, INDEX_COL_STRIDE: tl.constexpr,
    FIXED_PREFIX_WINDOW: tl.constexpr = False,
    PAGE_SLOTS: tl.constexpr = 128,
    HIDDEN_SIZE: tl.constexpr = 0, HIDDEN_BLOCK: tl.constexpr = 0,
    HIDDEN_ROW_STRIDE: tl.constexpr = 0, HIDDEN_COL_STRIDE: tl.constexpr = 0,
):
    task = tl.program_id(0)
    step, request = task // BATCH, task % BATCH
    is_live = request < RAW_BATCH
    base_pos = tl.load(POS + (request * ROWS + ROWS - 1) * POS_STRIDE, mask=is_live, other=0)
    live_kv_len = tl.maximum(base_pos, 1) if FIXED_PREFIX_WINDOW else base_pos + step + 1
    kv_len = tl.where(is_live, live_kv_len, 1)
    row = tl.arange(0, BLOCK_ROWS)
    row_valid = row < ROWS
    row_live = row_valid & is_live
    source = request * ROWS + row
    src_slot = step * RAW_BATCH * ROWS + source
    destination = step * BATCH * ROWS + source
    base_row_pos = tl.load(POS + source * POS_STRIDE, row_live, 0)
    pos = tl.where(row_live, base_row_pos + step, 0)
    ids = tl.load(IDS + source * IDS_STRIDE, row_live, 0)
    slots = tl.load(SLOTS + src_slot * SLOTS_STRIDE, row_live, 0)
    tl.store(OUT_IDS + source, ids, row_valid & (step == 0))
    tl.store(OUT_POS + destination, pos, row_valid)
    tl.store(OUT_SLOTS + destination, slots, row_valid)
    tl.store(OUT_Q_LEN + task, ROWS)
    tl.store(OUT_KV_LEN + task, kv_len)

    pages = tl.arange(0, PAGE_SLOTS)
    offset = pages * PAGE_SIZE
    request_id = tl.load(REQS + request * REQS_STRIDE, mask=is_live, other=0).to(tl.int64)
    active = is_live & (offset < kv_len) & (offset < TABLE_WIDTH)
    slots_for_page = tl.load(
        REQ_TABLE + request_id * TABLE_ROW_STRIDE + offset.to(tl.int64) * TABLE_COL_STRIDE,
        active, 0,
    )
    pad_page = tl.where((~is_live) & (pages == 0), 0, -1)
    tl.store(OUT_PAGES + task * PAGE_SLOTS + pages,
             tl.where(active, slots_for_page >> PAGE_SHIFT, pad_page))

    channels = tl.arange(0, 64)
    # Match the model backend: split halves or adjacent even/odd RoPE pairs.
    rope_channels = channels % 32 if SPLIT_HALF else channels // 2
    cache_offset = (
        pos[:, None] * ROPE_ROW_STRIDE
        + rope_channels[None, :] * ROPE_COL_STRIDE
    )
    cos = tl.load(ROPE + cache_offset, row_valid[:, None], 0)
    sin = tl.load(ROPE + cache_offset + 32 * ROPE_COL_STRIDE, row_valid[:, None], 0)
    rope_offset = destination[:, None] * 64 + channels[None, :]
    tl.store(OUT_COS + rope_offset, cos, row_valid[:, None])
    tl.store(OUT_SIN + rope_offset, sin, row_valid[:, None])

    index_offset = pos[:, None] * INDEX_ROW_STRIDE + (channels[None, :] // 2) * INDEX_COL_STRIDE
    index_cos = tl.load(INDEX_ROPE + index_offset, row_valid[:, None], 0)
    index_sin = tl.load(INDEX_ROPE + index_offset + 32 * INDEX_COL_STRIDE, row_valid[:, None], 0)
    tl.store(OUT_INDEX_COS + rope_offset, index_cos, row_valid[:, None])
    tl.store(OUT_INDEX_SIN + rope_offset, index_sin, row_valid[:, None])

    if SHORT_INDICES:
        index = tl.arange(0, SHORT_INDICES)
        live_visible = tl.maximum(base_row_pos, 1) if FIXED_PREFIX_WINDOW else pos + 1
        visible = tl.where(is_live, live_visible, 1)
        idx = tl.where(index[None, :] < visible[:, None], index[None, :], -1)
        tl.store(
            OUT_SHORT_INDICES + destination[:, None] * SHORT_INDICES + index[None, :],
            idx, row_valid[:, None],
        )

    if HIDDEN_SIZE:
        col = tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = (col < HIDDEN_SIZE) & (step == 0)
        value = tl.load(
            HIDDEN + request * HIDDEN_ROW_STRIDE + col * HIDDEN_COL_STRIDE,
            hidden_mask & is_live, 0,
        )
        tl.store(OUT_HIDDEN + request * HIDDEN_SIZE + col, value, hidden_mask)


def stage_target(
    buffers, ids, positions, slots, request_indices, table, rope, page_size, *,
    steps=1, split_half=True, index_rope=None, fixed_prefix_window=False, hidden=None,
    padded_batch=None,
):
    """Stage ids, positions, slots and KV metadata into the fixed target buffers."""
    raw_batch = request_indices.numel()
    batch = raw_batch if padded_batch is None else int(padded_batch)
    if not raw_batch or raw_batch > batch or ids.numel() % raw_batch:
        raise ValueError("Target staging requires equal query widths per request")
    rows = ids.numel() // raw_batch
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError("Fused target staging requires a power-of-two page size")
    page_slots = buffers.block_tables.shape[1]
    if page_slots <= 0 or page_slots & (page_slots - 1):
        raise ValueError("Fused target staging requires a power-of-two block_tables width")
    indices = getattr(buffers, "short_context_indices", None)
    short_indices = indices.shape[-1] if indices is not None else 0
    if short_indices and (short_indices & (short_indices - 1)):
        raise ValueError("Fused target staging requires a power-of-two short_context_indices width")
    ids = ids.reshape(-1)
    positions = positions.reshape(-1)
    slots = slots.reshape(-1)
    request_indices = request_indices.reshape(-1)
    index_rope = rope if index_rope is None else index_rope
    hidden_size, hidden_row_stride, hidden_col_stride = 0, 0, 0
    if hidden is not None:
        if rows != 1:
            raise ValueError("Hidden staging requires one draft token per request")
        if not buffers.previous_hidden_states.is_contiguous():
            raise ValueError("Hidden staging requires a contiguous output buffer")
        hidden_size = hidden.shape[1]
        hidden_row_stride, hidden_col_stride = hidden.stride()
    _stage_target[(steps * batch,)](
        ids, positions, slots, request_indices, table, rope, index_rope,
        buffers.input_ids, buffers.positions, buffers.slot_mapping,
        buffers.block_tables, buffers.kv_seq_len, buffers.q_seq_len,
        buffers.mla_cos_cache, buffers.mla_sin_cache,
        buffers.indexer_cos_cache, buffers.indexer_sin_cache,
        indices if indices is not None else buffers.q_seq_len,
        hidden if hidden is not None else ids,
        buffers.previous_hidden_states if hidden is not None else ids,
        raw_batch,
        batch, rows, triton.next_power_of_2(rows),
        short_indices, positions.stride(0), ids.stride(0),
        slots.stride(0), request_indices.stride(0),
        table.stride(0), table.stride(1), table.shape[1], page_size, page_size.bit_length() - 1,
        rope.stride(0), rope.stride(1), split_half, index_rope.stride(0), index_rope.stride(1),
        PAGE_SLOTS=page_slots,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_BLOCK=triton.next_power_of_2(hidden_size) if hidden_size else 0,
        HIDDEN_ROW_STRIDE=hidden_row_stride,
        HIDDEN_COL_STRIDE=hidden_col_stride,
        FIXED_PREFIX_WINDOW=bool(fixed_prefix_window), num_warps=1,
    )
