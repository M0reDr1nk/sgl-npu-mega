"""``torch.ops.mk_triton.qk_norm_rope_update_kvcache`` — Fused Q/K RMSNorm + RoPE + KV cache write."""

import math
from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.capture import OpNode
from blade.graph.capture.registry import _get_capture_context
from .utils import megakernel, restore_ptr_from_b64, KernelType, OpType


def _qk_norm_rope_schema():
    from ascendmk_dp import SchemaBuilder, ShapeDimExpr, Kind, dim, all, dataDep, MemoryPool

    sb = SchemaBuilder("qk_norm_rope_kv")
    sb.inputs(["qkv", "key_cache", "value_cache", "block_tables", "kv_lens",
              "q_norm_w", "k_norm_w", "cos", "sin"])

    n_q_heads = ShapeDimExpr()
    n_q_heads.kind = Kind.Sub
    n_q_heads.lhs = ShapeDimExpr.tensorDim("qkv", 2)
    two_kv = ShapeDimExpr()
    two_kv.kind = Kind.Mul
    two_kv.lhs = ShapeDimExpr.constantValue(2)
    two_kv.rhs = ShapeDimExpr.tensorDim("key_cache", 2)
    n_q_heads.rhs = two_kv

    sb.outputs(["q_out"]).output("q_out").like(sb.input("qkv")).shape([
        ShapeDimExpr.tensorDim("qkv", 0),
        ShapeDimExpr.tensorDim("qkv", 1),
        n_q_heads,
        ShapeDimExpr.tensorDim("qkv", 3),
    ]).poolHint(MemoryPool.Recyclable)
    sb.outputTile("q_out") \
        .tileDims(["token", "head"]) \
        .reads("qkv", [dim("token"), dim("token"), dim("head"), all()]) \
        .reads("key_cache", [dataDep()]) \
        .reads("value_cache", [dataDep()]) \
        .reads("block_tables", [dim("token"), dataDep()]) \
        .reads("kv_lens", [dim("token")]) \
        .reads("q_norm_w", [all()]) \
        .reads("k_norm_w", [all()]) \
        .reads("cos", [dataDep()]) \
        .reads("sin", [dataDep()])
    return sb


def _qk_norm_rope_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_H = constexprs.get("BLOCK_H", 1)
    return [{"outputName": "q_out", "sizes": [1, BLOCK_H]}]



@triton.jit
def tile_qk_norm_rope_kv(
    tile_id, tile_count,
    qkv_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_ptr,
    q_norm_w_ptr, k_norm_w_ptr, cos_ptr, sin_ptr, q_out_ptr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BLOCKS_PER_SEQ: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tl.static_assert(NUM_Q_HEADS % BLOCK_H == 0)
    tl.static_assert(NUM_KV_HEADS % BLOCK_H == 0)

    TOTAL_HEADS = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    QK_HEADS = NUM_Q_HEADS + NUM_KV_HEADS
    num_head_blocks = QK_HEADS // BLOCK_H
    token_idx = tile_id // num_head_blocks
    head_block_idx = tile_id % num_head_blocks

    S: tl.constexpr = 1
    b_idx = token_idx // S
    kv_total = tl.load(kv_lens_ptr + b_idx)
    global_seq_id = kv_total - S
    page_id = global_seq_id // PAGE_SIZE
    phys_block_id = tl.load(block_table_ptr + b_idx * MAX_BLOCKS_PER_SEQ + page_id).to(tl.int64)
    page_offset = global_seq_id % PAGE_SIZE

    head_start = head_block_idx * BLOCK_H
    half: tl.constexpr = HEAD_DIM // 2

    # 区间边界
    kv_start = NUM_Q_HEADS

    # ---------- 使用 make_block_ptr 加载当前 token 的 head 块 ----------
    token_base = qkv_ptr + token_idx * TOTAL_HEADS * HEAD_DIM
    data_block_ptr = tl.make_block_ptr(
        base=token_base,
        shape=(TOTAL_HEADS, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(head_start, 0),
        block_shape=(BLOCK_H, HEAD_DIM),
        order=(1, 0)
    )
    x = tl.load(data_block_ptr, boundary_check=(0, 1))

    if head_start < kv_start:
        w = tl.load(q_norm_w_ptr + tl.arange(0, HEAD_DIM))
        # RMSNorm
        x2 = x * x
        sq = tl.sum(x2, axis=1) / HEAD_DIM
        rms = tl.rsqrt(sq + EPS)
        y = w[None, :] * (x * rms[:, None])
        # RoPE
        y = tl.reshape(y, (BLOCK_H, half, 2))
        y0, y1 = tl.split(y)
        cos_row = tl.load(cos_ptr + global_seq_id * half + tl.arange(0, half))
        sin_row = tl.load(sin_ptr + global_seq_id * half + tl.arange(0, half))
        new0 = y0 * cos_row[None, :] - y1 * sin_row[None, :]
        new1 = y1 * cos_row[None, :] + y0 * sin_row[None, :]
        # 存储 Q
        out_base = q_out_ptr + token_idx * NUM_Q_HEADS * HEAD_DIM

        out_block_ptr0 = tl.make_block_ptr(
            base=out_base,
            shape=(NUM_Q_HEADS, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(head_start, 0),
            block_shape=(BLOCK_H, half),
            order=(1, 0)
        )
        tl.store(out_block_ptr0, new0.to(tl.bfloat16))
        out_block_ptr1 = tl.make_block_ptr(
            base=out_base,
            shape=(NUM_Q_HEADS, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(head_start, half),
            block_shape=(BLOCK_H, half),
            order=(1, 0)
        )
        tl.store(out_block_ptr1, new1.to(tl.bfloat16))
    else:
        kv_head_start = head_start - NUM_Q_HEADS
        # ---- K 处理 ----
        w = tl.load(k_norm_w_ptr + tl.arange(0, HEAD_DIM))
        x2 = x * x
        sq = tl.sum(x2, axis=1) / HEAD_DIM
        rms = tl.rsqrt(sq + EPS)
        y = w[None, :] * (x * rms[:, None])
        y = tl.reshape(y, (BLOCK_H, half, 2))
        y0, y1 = tl.split(y)
        cos_row = tl.load(cos_ptr + global_seq_id * half + tl.arange(0, half))
        sin_row = tl.load(sin_ptr + global_seq_id * half + tl.arange(0, half))
        new0 = y0 * cos_row[None, :] - y1 * sin_row[None, :]
        new1 = y1 * cos_row[None, :] + y0 * sin_row[None, :]

        # 存储 K 到 cache
        page_base = (phys_block_id * PAGE_SIZE + page_offset) * NUM_KV_HEADS * HEAD_DIM
        kv_head_ids = kv_head_start + tl.arange(0, BLOCK_H)
        base_offsets = page_base + kv_head_ids[:, None] * HEAD_DIM
        ptrs0 = k_cache_ptr + base_offsets + tl.arange(0, half)[None, :]
        ptrs1 = k_cache_ptr + base_offsets + (half + tl.arange(0, half))[None, :]
        tl.store(ptrs0, new0.to(ptrs0.dtype.element_ty))
        tl.store(ptrs1, new1.to(ptrs1.dtype.element_ty))
        # ---------- V 分支：无 Norm，无 RoPE，直接存储 ----------
        v_head_start = kv_head_start + NUM_KV_HEADS
        v_base = qkv_ptr + token_idx * TOTAL_HEADS * HEAD_DIM
        v_block_ptr = tl.make_block_ptr(
            base=v_base,
            shape=(TOTAL_HEADS, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(v_head_start, 0),
            block_shape=(BLOCK_H, HEAD_DIM),
            order=(1, 0)
        )
        v_vals = tl.load(v_block_ptr, boundary_check=(0, 1))
        # 存储 V 到 cache
        v_base_offsets = page_base + kv_head_ids[:, None] * HEAD_DIM
        v_ptrs = v_cache_ptr + v_base_offsets + tl.arange(0, HEAD_DIM)[None, :]
        tl.store(v_ptrs, v_vals)


# ── Triton mega kernel ─────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_decode_qk_norm_rope(
    io_tensors,
    tile_id,
    tile_count,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BLOCKS_PER_SEQ: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    if tile_id >= tile_count:
        return

    qkv_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    k_cache_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    v_cache_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
    block_table_ptr = restore_ptr_from_b64(io_tensors + 3, tl.int32)
    kv_lens_ptr = restore_ptr_from_b64(io_tensors + 4, tl.int32)
    q_norm_w_ptr = restore_ptr_from_b64(io_tensors + 5, tl.bfloat16)
    k_norm_w_ptr = restore_ptr_from_b64(io_tensors + 6, tl.bfloat16)
    sin_ptr = restore_ptr_from_b64(io_tensors + 7, tl.float32)
    cos_ptr = restore_ptr_from_b64(io_tensors + 8, tl.float32)
    q_out_ptr = restore_ptr_from_b64(io_tensors + 9, tl.bfloat16)
    tile_qk_norm_rope_kv(
        tile_id, tile_count,
        qkv_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_ptr,
        q_norm_w_ptr, k_norm_w_ptr, cos_ptr, sin_ptr, q_out_ptr,
        NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_SIZE, MAX_BLOCKS_PER_SEQ,
        EPS, BLOCK_H
    )


# ── Triton kernel (eager mode, no autotune) ──────────────────────────────────
def qwen3_qk_norm_prune(configs, named_args, **kwargs):  
    # 从 named_args 中获取运行时参数 M 的值
    kv_heads = kwargs['NUM_KV_HEADS']
    pruned_configs = []
    for config in configs:
        block_h = config.kwargs['BLOCK_H']
        if kv_heads % block_h != 0:
            continue
        pruned_configs.append(config)
    # 确保至少返回一个配置，否则会出错
    return pruned_configs if pruned_configs else configs


@megakernel(
    mega_kernel=mega_decode_qk_norm_rope,
    kernel_type=KernelType.TRITON_VEC,
    op_type=OpType.RMSNorm,
    schema_fn=_qk_norm_rope_schema,
    tiling_fn=_qk_norm_rope_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_H': 1}),
        triton.Config({'BLOCK_H': 2}),
        triton.Config({'BLOCK_H': 4}),
        triton.Config({'BLOCK_H': 8}),
    ],
    key=['NUM_Q_HEADS', 'NUM_KV_HEADS', 'HEAD_DIM'],
    prune_configs_by={
        'early_config_prune': qwen3_qk_norm_prune,
    }
)
@triton.jit
def _qk_norm_rope_kv_kernel(
    qkv_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_ptr,
    q_norm_w_ptr, k_norm_w_ptr, cos_ptr, sin_ptr, q_out_ptr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BLOCKS_PER_SEQ: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_count = tl.num_programs(0)
    tile_qk_norm_rope_kv(
        pid, tile_count,
        qkv_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, kv_lens_ptr,
        q_norm_w_ptr, k_norm_w_ptr, cos_ptr, sin_ptr, q_out_ptr,
        NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_SIZE, MAX_BLOCKS_PER_SEQ,
        EPS, BLOCK_H
    )

# ── Host wrapper ─────────────────────────────────────────────────────────────

def _qk_norm_rope_kv_triton(
    qkv: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    B, S, total_heads, head_dim = qkv.shape
    n_kv_heads = key_cache.shape[2]
    n_heads = total_heads - 2 * n_kv_heads
    PAGE_SIZE = key_cache.shape[1]
    MAX_BLOCKS_PER_SEQ = block_tables.shape[1]

    q_out = torch.empty(B, S, n_heads, head_dim, dtype=qkv.dtype, device=qkv.device)
    grid = (B * S,)

    _qk_norm_rope_kv_kernel[grid](
        qkv,
        key_cache, value_cache, block_tables, kv_lens,
        q_norm_weight, k_norm_weight, cos, sin,
        q_out,
        NUM_Q_HEADS=n_heads,
        NUM_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=PAGE_SIZE,
        MAX_BLOCKS_PER_SEQ=MAX_BLOCKS_PER_SEQ,
        EPS=eps,
    )
    return q_out


# ── Capture-aware impl ──────────────────────────────────────────────────────
def _impl_qk_norm_rope_update_kvcache(
    qkv: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    out = _qk_norm_rope_kv_triton(
        qkv, key_cache, value_cache, block_tables, kv_lens,
        q_norm_weight, k_norm_weight, cos, sin, eps,
    )
    ctx = _get_capture_context()
    if ctx is not None:
        opnode = OpNode.from_capture(
            op_name="qk_norm_rope_kv",
            inputs=[qkv],
            outputs=[out],
            kernel_bundle=_qk_norm_rope_kv_kernel.kernelBundle,
            is_triton=True,
        )
        return ctx.record(opnode)
    return out