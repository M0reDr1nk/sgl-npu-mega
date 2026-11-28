"""``torch.ops.mk_triton.paged_gqa`` — Paged Grouped-Query Attention (prefill + decode)."""

from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.ops import TritonOp, register, CaptureResult, megakernel, restore_ptr_from_b64, KernelType, OpType


# Op types registered locally — the core OpType is an open enum.
FlashAttention = OpType.register("FlashAttention")


def _paged_gqa_schema():
    from ascendmk_dp import SchemaBuilder, dim, all, dataDep, MemoryPool

    sb = SchemaBuilder("paged_gqa")
    sb.inputs(["q", "key_cache", "value_cache", "block_tables", "kv_lens"])
    sb.outputs(["out"]).output("out").shapeLike(sb.input("q")).poolHint(MemoryPool.Recyclable)
    sb.outputTile("out") \
        .tileDims(["batch", "head"]) \
        .reads("q", [dim("batch"), dim("head"), all()]) \
        .reads("key_cache", [dataDep()]) \
        .reads("value_cache", [dataDep()]) \
        .reads("block_tables", [dim("batch"), dataDep()]) \
        .reads("kv_lens", [dim("batch")])
    return sb


def _paged_gqa_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_Q = constexprs.get("BLOCK_Q", 4)
    return [{"outputName": "out", "sizes": [1, BLOCK_Q]}]


@triton.jit
def tile_paged_gqa_decode_kernel(
    tile_id, tile_count,
    q_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_ptr, out_ptr,
    sm_scale: tl.constexpr,
    B: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, Q_HEADS_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr, MAX_BLOCKS_PER_SEQ: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    tl.static_assert(Q_HEADS_PER_KV % BLOCK_Q == 0)
    tl.static_assert(PAGE_SIZE % BLOCK_N == 0)
    num_tiles = B * NUM_Q_HEADS // BLOCK_Q
    if tile_id >= num_tiles:
        return

    b_idx = tile_id // (NUM_Q_HEADS // BLOCK_Q)
    q_head_group = tile_id % (NUM_Q_HEADS // BLOCK_Q)
    head_start = q_head_group * BLOCK_Q
    kv_head = head_start // Q_HEADS_PER_KV


    q_batch_stride = NUM_Q_HEADS * HEAD_DIM
    q_head_stride = HEAD_DIM
    block_stride = PAGE_SIZE * NUM_KV_HEADS * HEAD_DIM
    page_stride = NUM_KV_HEADS * HEAD_DIM
    head_stride = HEAD_DIM

    kv_len = tl.load(kv_lens_ptr + b_idx)
    num_pages = tl.cdiv(kv_len, PAGE_SIZE)
    # ---- Q: 2D slice (BLOCK_Q, HEAD_DIM) ----
    q_offset = b_idx * q_batch_stride + head_start * q_head_stride
    q_block_ptr = tl.make_block_ptr(
        base=q_ptr + q_offset,
        shape=(BLOCK_Q, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_Q, BLOCK_D),
        order=(1, 0)
    )
    q = tl.load(q_block_ptr)

    # Online softmax accumulators
    m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

    # ---- Process pages ----
    for page_idx in range(num_pages):
        phys_block_id = tl.load(block_table_ptr + b_idx * MAX_BLOCKS_PER_SEQ + page_idx).to(tl.int64)
        # Base K/V offset of the current page (global)
        page_base_offset = phys_block_id * block_stride + \
            (page_idx * PAGE_SIZE) * page_stride + kv_head * head_stride
        # Create K and V block pointers covering the whole page (shape (PAGE_SIZE, HEAD_DIM))
        k_page_ptr = tl.make_block_ptr(
            base=k_cache_ptr + page_base_offset,
            shape=(PAGE_SIZE, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(0, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0)
        )
        v_page_ptr = tl.make_block_ptr(
            base=v_cache_ptr + page_base_offset,
            shape=(PAGE_SIZE, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(0, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0)
        )
        for n_start in range(0, PAGE_SIZE, BLOCK_N):
            seq_start = page_idx * PAGE_SIZE + n_start
            n_idx = seq_start + tl.arange(0, BLOCK_N)
            mask_n = n_idx < kv_len

            k_ptr = tl.advance(k_page_ptr, (n_start, 0))
            v_ptr = tl.advance(v_page_ptr, (n_start, 0))
            
            # ---- K: 2D slice (BLOCK_N, HEAD_DIM) ----
            k = tl.load(k_ptr)
            # QK^T
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            # Online softmax update
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            scale = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * scale + tl.sum(p, axis=1)
            m_i = m_new

            # ---- V: 2D slice (BLOCK_N, HEAD_DIM) ----
            v = tl.load(v_ptr)
            # Accumulate
            acc_scaled = acc * scale[:, None]
            dot_result = tl.dot(p.to(tl.bfloat16), v)
            acc = acc_scaled + dot_result
    # Write output
    acc = acc / l_i[:, None]
    out_offset = b_idx * q_batch_stride + head_start * q_head_stride
    out_block_ptr = tl.make_block_ptr(
        base=out_ptr + out_offset,
        shape=(BLOCK_Q, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_Q, BLOCK_D),
        order=(1, 0)
    )
    tl.store(out_block_ptr, acc.to(tl.bfloat16))


# ── Triton mega kernel ─────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_paged_gqa_kernel(
    io_tensors,
    tile_id,
    tile_count,
    sm_scale: tl.constexpr,
    B: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BLOCKS_PER_SEQ: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    if tile_id >= tile_count:
        return

    # -- restore pointers --
    q_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    k_cache_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    v_cache_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
    block_table_ptr = restore_ptr_from_b64(io_tensors + 3, tl.int32)
    kv_lens_ptr = restore_ptr_from_b64(io_tensors + 4, tl.int32)
    out_ptr = restore_ptr_from_b64(io_tensors + 5, tl.bfloat16)

    tile_paged_gqa_decode_kernel(
        tile_id,
        tile_count,
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_table_ptr,
        kv_lens_ptr,
        out_ptr,
        sm_scale,
        B,
        NUM_Q_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        Q_HEADS_PER_KV,
        PAGE_SIZE,
        MAX_BLOCKS_PER_SEQ,
        BLOCK_D,
        BLOCK_N,
        BLOCK_Q
    )


# ── Triton kernel (eager decode: one program per q_head) ─────────────────────
@megakernel(
    mega_kernel=mega_paged_gqa_kernel,
    kernel_type=KernelType.TRITON_MIX,
    op_type=FlashAttention,
    schema_fn=_paged_gqa_schema,
    tiling_fn=_paged_gqa_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_Q': 4,  'BLOCK_N': 8,}),
        triton.Config({'BLOCK_Q': 4,  'BLOCK_N': 4,}),
        triton.Config({'BLOCK_Q': 4,  'BLOCK_N': 2,}),
        triton.Config({'BLOCK_Q': 4,  'BLOCK_N': 1,}),
        triton.Config({'BLOCK_Q': 2,  'BLOCK_N': 8,}),
        triton.Config({'BLOCK_Q': 2,  'BLOCK_N': 4,}),
        triton.Config({'BLOCK_Q': 2,  'BLOCK_N': 1,}),
    ],
    key=['Q_HEADS_PER_KV', 'PAGE_SIZE'],
)
@triton.jit
def _paged_gqa_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    kv_lens_ptr,
    out_ptr,
    sm_scale: tl.constexpr,
    B: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS_PER_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BLOCKS_PER_SEQ: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = B * NUM_Q_HEADS // BLOCK_Q
    for tile_id in range(pid, tile_count, ncore):
        tile_paged_gqa_decode_kernel(
            tile_id,
            tile_count,
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            block_table_ptr,
            kv_lens_ptr,
            out_ptr,
            sm_scale,
            B,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            Q_HEADS_PER_KV,
            PAGE_SIZE,
            MAX_BLOCKS_PER_SEQ,
            BLOCK_D,
            BLOCK_N,
            BLOCK_Q
        )

# ── Host wrappers ────────────────────────────────────────────────────────────
def _paged_gqa_triton(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    B, _, n_heads, head_dim = q.shape
    n_kv_heads = key_cache.shape[2]
    PAGE_SIZE = key_cache.shape[1]
    MAX_BLOCKS_PER_SEQ = block_tables.shape[1]
    q_heads_per_kv = n_heads // n_kv_heads

    out = torch.empty(B, n_heads, head_dim, dtype=q.dtype, device=q.device)
    ncore = 24
    grid = (ncore,)
    _paged_gqa_decode_kernel[grid](
        q, key_cache, value_cache, block_tables, kv_lens, out,
        sm_scale=sm_scale,
        B=B, NUM_Q_HEADS=n_heads, NUM_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim, Q_HEADS_PER_KV=q_heads_per_kv,
        PAGE_SIZE=PAGE_SIZE, MAX_BLOCKS_PER_SEQ=MAX_BLOCKS_PER_SEQ,
        BLOCK_D=head_dim,
    )
    return out

# ── Capture-aware impl ──────────────────────────────────────────────────────
@register("mk_triton")
class PagedGqaOp(TritonOp):
    schema = ("paged_gqa(Tensor q, Tensor key_cache, Tensor value_cache, "
              "Tensor block_tables, Tensor kv_lens, "
              "float sm_scale, float soft_cap=0.0) -> Tensor")

    def capture(self, q, key_cache, value_cache, block_tables, kv_lens, sm_scale, soft_cap=0.0):
        out = _paged_gqa_triton(
            q, key_cache, value_cache, block_tables, kv_lens, sm_scale
        )
        return CaptureResult(
            inputs=(q,),
            outputs=(out,),
        )

    def constexprs(self, *args, **kwargs):
        return dict(_paged_gqa_decode_kernel.constexprs)

    def reshape(self, recorded, meta):
        return recorded

    def eager(self, q, key_cache, value_cache, block_tables, kv_lens, sm_scale, soft_cap=0.0):
        return _paged_gqa_triton(
            q, key_cache, value_cache, block_tables, kv_lens, sm_scale
        )


PagedGqaOp.bundle = _paged_gqa_decode_kernel.kernelBundle
