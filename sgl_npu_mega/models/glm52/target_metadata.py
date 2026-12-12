"""Stage one packed target batch directly into the captured input buffers."""

import os
import triton
import triton.language as tl


@triton.jit
def _stage_target(  # pylint: disable=invalid-name
    IDS, POS, SLOTS, REQS, REQ_TABLE, ROPE, INDEX_ROPE,
    OUT_IDS, OUT_POS, OUT_SLOTS, OUT_PAGES, OUT_KV_LEN, OUT_Q_LEN,
    OUT_COS, OUT_SIN, OUT_INDEX_COS, OUT_INDEX_SIN, OUT_SHORT_INDICES,
    HIDDEN, OUT_HIDDEN,
    BATCH: tl.constexpr, ROWS: tl.constexpr, BLOCK_ROWS: tl.constexpr, SHORT_INDICES: tl.constexpr,
    POS_STRIDE: tl.constexpr, IDS_STRIDE: tl.constexpr,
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
    base_pos = tl.load(POS + (request * ROWS + ROWS - 1) * POS_STRIDE)
    kv_len = tl.maximum(base_pos, 1) if FIXED_PREFIX_WINDOW else base_pos + step + 1
    row = tl.arange(0, BLOCK_ROWS)
    source = request * ROWS + row
    destination = step * BATCH * ROWS + source
    base_row_pos = tl.load(POS + source * POS_STRIDE, row < ROWS, 0)
    pos = base_row_pos + step
    ids = tl.load(IDS + source * IDS_STRIDE, row < ROWS, 0)
    slots = tl.load(SLOTS + destination, row < ROWS, 0)
    tl.store(OUT_IDS + source, ids, (row < ROWS) & (step == 0))
    tl.store(OUT_POS + destination, pos, row < ROWS)
    tl.store(OUT_SLOTS + destination, slots, row < ROWS)
    tl.store(OUT_Q_LEN + task, ROWS)
    tl.store(OUT_KV_LEN + task, kv_len)

    pages = tl.arange(0, PAGE_SLOTS)
    offset = pages * PAGE_SIZE
    request_id = tl.load(REQS + request)
    active = (offset < kv_len) & (offset < TABLE_WIDTH)
    slots_for_page = tl.load(
        REQ_TABLE + request_id * TABLE_ROW_STRIDE + offset * TABLE_COL_STRIDE,
        active, 0,
    )
    tl.store(OUT_PAGES + task * PAGE_SLOTS + pages,
             tl.where(active, slots_for_page >> PAGE_SHIFT, -1))

    channels = tl.arange(0, 64)
    # Match the model backend: split halves or adjacent even/odd RoPE pairs.
    rope_channels = channels % 32 if SPLIT_HALF else channels // 2
    cache_offset = (
        pos[:, None] * ROPE_ROW_STRIDE
        + rope_channels[None, :] * ROPE_COL_STRIDE
    )
    cos = tl.load(ROPE + cache_offset, row[:, None] < ROWS, 0)
    sin = tl.load(ROPE + cache_offset + 32 * ROPE_COL_STRIDE, row[:, None] < ROWS, 0)
    rope_offset = destination[:, None] * 64 + channels[None, :]
    tl.store(OUT_COS + rope_offset, cos, row[:, None] < ROWS)
    tl.store(OUT_SIN + rope_offset, sin, row[:, None] < ROWS)

    index_offset = pos[:, None] * INDEX_ROW_STRIDE + (channels[None, :] // 2) * INDEX_COL_STRIDE
    index_cos = tl.load(INDEX_ROPE + index_offset, row[:, None] < ROWS, 0)
    index_sin = tl.load(INDEX_ROPE + index_offset + 32 * INDEX_COL_STRIDE, row[:, None] < ROWS, 0)
    tl.store(OUT_INDEX_COS + rope_offset, index_cos, row[:, None] < ROWS)
    tl.store(OUT_INDEX_SIN + rope_offset, index_sin, row[:, None] < ROWS)

    if SHORT_INDICES:
        index = tl.arange(0, SHORT_INDICES)
        visible = tl.maximum(base_row_pos, 1) if FIXED_PREFIX_WINDOW else pos + 1
        idx = tl.where(index[None, :] < visible[:, None], index[None, :], -1)
        tl.store(
            OUT_SHORT_INDICES + destination[:, None] * SHORT_INDICES + index[None, :],
            idx, row[:, None] < ROWS,
        )

    if HIDDEN_SIZE:
        col = tl.arange(0, HIDDEN_BLOCK)
        value = tl.load(
            HIDDEN + request * HIDDEN_ROW_STRIDE + col * HIDDEN_COL_STRIDE,
            col < HIDDEN_SIZE, 0,
        )
        tl.store(OUT_HIDDEN + request * HIDDEN_SIZE + col, value, col < HIDDEN_SIZE)


def stage_target(
    buffers, ids, positions, slots, request_indices, table, rope, page_size, *,
    steps=1, split_half=True, index_rope=None, fixed_prefix_window=False, hidden=None,
):
    """Stage ids, positions, slots and KV metadata into the fixed target buffers."""
    batch = request_indices.numel()
    if not batch or ids.numel() % batch:
        raise ValueError("Target staging requires equal query widths per request")
    rows = ids.numel() // batch
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError("Fused target staging requires a power-of-two page size")
    indices = getattr(buffers, "short_context_indices", None)
    index_rope = rope if index_rope is None else index_rope
    hidden_size, hidden_row_stride, hidden_col_stride = 0, 0, 0
    if hidden is not None:
        if steps != 1 or rows != 1:
            raise ValueError("Hidden staging requires one draft token per request")
        hidden_size = hidden.shape[1]
        hidden_row_stride, hidden_col_stride = hidden.stride()
    shape_log = os.environ.get("MK_STAGE_SHAPE_LOG")
    if shape_log:
        import json as _json
        import time as _time

        def _align(tensor):
            return int(tensor.data_ptr()) % 16 if tensor is not None else None

        with open(shape_log, "a") as _handle:
            _handle.write(_json.dumps({
                "t": round(_time.time(), 3),
                "batch": int(batch), "rows": int(rows),
                "block_rows": int(triton.next_power_of_2(rows)),
                "short_indices": int(indices.shape[-1]) if indices is not None else 0,
                "table_width": int(table.shape[1]),
                "page_size": int(page_size), "page_slots": int(buffers.block_tables.shape[1]),
                "hidden_size": int(hidden_size),
                "fixed_prefix_window": bool(fixed_prefix_window),
                "split_half": bool(split_half), "steps": int(steps),
                "dtypes": {
                    "ids": str(ids.dtype), "positions": str(positions.dtype),
                    "table": str(table.dtype), "rope": str(rope.dtype),
                    "short": str(indices.dtype) if indices is not None else None,
                    "hidden": str(hidden.dtype) if hidden is not None else None,
                },
                "align": {
                    "ids": _align(ids), "positions": _align(positions),
                    "table": _align(table), "rope": _align(rope),
                    "short": _align(indices), "hidden": _align(hidden),
                },
                "strides": {
                    "pos": int(positions.stride(0)), "ids": int(ids.stride(0)),
                    "table": [int(table.stride(0)), int(table.stride(1))],
                    "rope": [int(rope.stride(0)), int(rope.stride(1))],
                },
            }) + "\n")

    _stage_target[(steps * batch,)](
        ids, positions, slots, request_indices, table, rope, index_rope,
        buffers.input_ids, buffers.positions, buffers.slot_mapping,
        buffers.block_tables, buffers.kv_seq_len, buffers.q_seq_len,
        buffers.mla_cos_cache, buffers.mla_sin_cache,
        buffers.indexer_cos_cache, buffers.indexer_sin_cache,
        indices if indices is not None else buffers.q_seq_len,
        hidden if hidden is not None else ids,
        buffers.previous_hidden_states if hidden is not None else ids,
        batch, rows, triton.next_power_of_2(rows),
        indices.shape[-1] if indices is not None else 0, positions.stride(0), ids.stride(0),
        table.stride(0), table.stride(1), table.shape[1], page_size, page_size.bit_length() - 1,
        rope.stride(0), rope.stride(1), split_half, index_rope.stride(0), index_rope.stride(1),
        PAGE_SLOTS=buffers.block_tables.shape[1],
        HIDDEN_SIZE=hidden_size,
        HIDDEN_BLOCK=triton.next_power_of_2(hidden_size) if hidden_size else 0,
        HIDDEN_ROW_STRIDE=hidden_row_stride,
        HIDDEN_COL_STRIDE=hidden_col_stride,
        FIXED_PREFIX_WINDOW=bool(fixed_prefix_window), num_warps=1,
    )
