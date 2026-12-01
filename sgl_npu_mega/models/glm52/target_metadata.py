"""Stage one packed target batch directly into the captured input buffers."""

import triton
import triton.language as tl


@triton.jit
def _stage_target(
    IDS, POS, SLOTS, REQS, REQ_TABLE, ROPE,
    OUT_IDS, OUT_POS, OUT_SLOTS, OUT_PAGES, OUT_KV_LEN, OUT_Q_LEN,
    OUT_COS, OUT_SIN, OUT_SHORT_INDICES,
    ROWS: tl.constexpr, BLOCK_ROWS: tl.constexpr, SHORT_INDICES: tl.constexpr,
    POS_STRIDE: tl.constexpr, IDS_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr, TABLE_COL_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_SHIFT: tl.constexpr,
    ROPE_ROW_STRIDE: tl.constexpr, ROPE_COL_STRIDE: tl.constexpr,
    SPLIT_HALF: tl.constexpr,
):
    step = tl.program_id(0)
    kv_len = tl.load(POS + (ROWS - 1) * POS_STRIDE) + step + 1
    row = tl.arange(0, BLOCK_ROWS)
    pos = tl.load(POS + row * POS_STRIDE, row < ROWS, 0) + step
    ids = tl.load(IDS + row * IDS_STRIDE, row < ROWS, 0)
    slots = tl.load(SLOTS + step * ROWS + row, row < ROWS, 0)
    tl.store(OUT_IDS + row, ids, (row < ROWS) & (step == 0))
    tl.store(OUT_POS + step * ROWS + row, pos, row < ROWS)
    tl.store(OUT_SLOTS + step * ROWS + row, slots, row < ROWS)
    tl.store(OUT_Q_LEN + step, ROWS)
    tl.store(OUT_KV_LEN + step, kv_len)

    pages = tl.arange(0, 128)
    offset = pages * PAGE_SIZE
    request = tl.load(REQS)
    active = (offset < kv_len) & (offset < TABLE_WIDTH)
    page_slots = tl.load(
        REQ_TABLE + request * TABLE_ROW_STRIDE + offset * TABLE_COL_STRIDE,
        active, 0,
    )
    tl.store(OUT_PAGES + step * 128 + pages, tl.where(active, page_slots >> PAGE_SHIFT, -1))

    channels = tl.arange(0, 64)
    # Match the model backend: split halves or adjacent even/odd RoPE pairs.
    # 与模型后端一致：分半排列或相邻奇偶配对。
    rope_channels = channels % 32 if SPLIT_HALF else channels // 2
    cache_offset = (
        pos[:, None] * ROPE_ROW_STRIDE
        + rope_channels[None, :] * ROPE_COL_STRIDE
    )
    cos = tl.load(ROPE + cache_offset, row[:, None] < ROWS, 0)
    sin = tl.load(ROPE + cache_offset + 32 * ROPE_COL_STRIDE, row[:, None] < ROWS, 0)
    rope_offset = (step * ROWS + row[:, None]) * 64 + channels[None, :]
    tl.store(OUT_COS + rope_offset, cos, row[:, None] < ROWS)
    tl.store(OUT_SIN + rope_offset, sin, row[:, None] < ROWS)

    if SHORT_INDICES:
        index = tl.arange(0, SHORT_INDICES)
        visible = kv_len - (ROWS - 1 - row)
        idx = tl.where(index[None, :] < visible[:, None], index[None, :], -1)
        tl.store(
            OUT_SHORT_INDICES + row[:, None] * SHORT_INDICES + index[None, :],
            idx, row[:, None] < ROWS,
        )


def stage_target(
    buffers, ids, positions, slots, request_indices, table, rope, page_size, *, steps=1, split_half=True
):
    rows = ids.numel()
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError("Fused target staging requires a power-of-two page size")
    indices = getattr(buffers, "short_context_indices", None)
    if indices is not None and steps != 1:
        raise ValueError("Short context indices are only staged for target verify")
    _stage_target[(steps,)](
        ids, positions, slots, request_indices, table, rope,
        buffers.input_ids, buffers.positions, buffers.slot_mapping,
        buffers.block_tables, buffers.kv_seq_len, buffers.q_seq_len,
        buffers.mla_cos_cache, buffers.mla_sin_cache,
        indices if indices is not None else buffers.q_seq_len,
        rows, triton.next_power_of_2(rows),
        indices.shape[-1] if indices is not None else 0, positions.stride(0), ids.stride(0),
        table.stride(0), table.stride(1), table.shape[1], page_size, page_size.bit_length() - 1,
        rope.stride(0), rope.stride(1), split_half, num_warps=1,
    )
