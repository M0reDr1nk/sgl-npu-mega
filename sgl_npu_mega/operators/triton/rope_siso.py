"""``torch.ops.mk_triton.rope_siso`` — single-input/single-output Rotary Position Embedding.

Applies RoPE to a single ``qk`` tensor (``[num_tokens, n_h, hd]``) using a
position-indexed ``cos_sin_cache`` (``[max_pos, rope_dim]`` with
``cos = [0 : rope_dim/2]`` and ``sin = [rope_dim/2 : rope_dim]``) and writes the
result to a fresh ``qk_out`` tensor (out-of-place).

Mirrors the triton ``matmul`` mega-kernel pattern: a per-tile kernel
``tile_rope_siso``, a ``mega_rope_siso`` launcher that restores io-tensor
pointers, an autotuned swizzle kernel, a host wrapper, and a capture-aware
``_impl_rope_siso`` that records an ``OpNode`` under ``DAGCapture``.
"""

from typing import Dict, List

import torch
import triton
import triton.language as tl
from torch import Tensor

from blade.graph.capture import OpNode
from blade.graph.capture.registry import _get_capture_context
from .utils import megakernel, restore_ptr_from_b64, KernelType, OpType


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def _rope_siso_schema():
    from ascendmk_dp import SchemaBuilder, ShapeDimExpr, dim, all, MemoryPool

    sb = SchemaBuilder("rope_siso")
    sb.inputs(["qk", "cos_sin_cache", "position"])
    sb.outputs(["qk_out"]).output("qk_out").like(sb.input("qk")).shape([
        ShapeDimExpr.tensorDim("qk", 0),
        ShapeDimExpr.tensorDim("qk", 1),
        ShapeDimExpr.tensorDim("qk", 2),
    ]).poolHint(MemoryPool.Recyclable)
    sb.outputTile("qk_out").tileDims(["token", "head", "dim"]).reads(
        "qk", [dim("token"), dim("head"), dim("dim")]
    ).reads(
        "cos_sin_cache", [all(), all()]
    ).reads(
        "position", [dim("token")]
    )
    return sb


def _rope_siso_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    block_h = constexprs.get("BLOCK_H", min(16, outputs[0].shape[1]))
    hd = outputs[0].shape[2]
    return [{"outputName": "qk_out", "sizes": [1, block_h, hd]}]


@triton.jit
def tile_rope_siso(
        tile_id, tile_count,
        qk_ptr, qk_out_ptr, cos_sin_ptr, pos_ptr,
        NUM_TOKENS: tl.constexpr,
        N_H: tl.constexpr,
        HD: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        PAD_N_H: tl.constexpr,
        PAD_HALF: tl.constexpr,
        PAD_NOPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        IS_NEOX_STYLE: tl.constexpr,
):
    num_head_blocks: tl.constexpr = N_H // BLOCK_H
    token_idx = tile_id // num_head_blocks
    head_block_idx = tile_id % num_head_blocks
    head_start = head_block_idx * BLOCK_H

    HALF: tl.constexpr = ROPE_DIM // 2
    NOPE: tl.constexpr = HD - ROPE_DIM

    qk_row_stride: tl.constexpr = N_H * HD
    qk_in = qk_ptr + token_idx.to(tl.int64) * qk_row_stride
    qk_out = qk_out_ptr + token_idx.to(tl.int64) * qk_row_stride

    ahalf = tl.arange(0, PAD_HALF)
    half_mask = ahalf < HALF
    pos_idx = tl.load(pos_ptr + token_idx).to(tl.int64)
    csc = cos_sin_ptr + pos_idx * ROPE_DIM
    cos_row = tl.load(csc + ahalf, mask=half_mask, other=0).to(tl.float32)
    sin_row = tl.load(csc + HALF + ahalf, mask=half_mask, other=0).to(tl.float32)

    hh = head_start + tl.arange(0, PAD_N_H)
    head_mask_1d = (hh < N_H) & (hh < head_start + BLOCK_H)
    if IS_NEOX_STYLE:
        first_offs = hh[:, None] * HD + ahalf[None, :]
        second_offs = first_offs + HALF
    else:
        first_offs = hh[:, None] * HD + 2 * ahalf[None, :]
        second_offs = first_offs + 1
    rope_mask = head_mask_1d[:, None] & half_mask[None, :]
    qk_tile_1 = tl.load(qk_in + first_offs, mask=rope_mask, other=0).to(tl.float32)
    qk_tile_2 = tl.load(qk_in + second_offs, mask=rope_mask, other=0).to(tl.float32)
    tl.store(qk_out + first_offs,
             qk_tile_1 * cos_row[None, :] - qk_tile_2 * sin_row[None, :],
             mask=rope_mask)
    tl.store(qk_out + second_offs,
             qk_tile_2 * cos_row[None, :] + qk_tile_1 * sin_row[None, :],
             mask=rope_mask)

    if NOPE > 0:
        anope = tl.arange(0, PAD_NOPE)
        nope_mask_1d = anope < NOPE
        nope_offs = hh[:, None] * HD + ROPE_DIM + anope[None, :]
        nope_mask = head_mask_1d[:, None] & nope_mask_1d[None, :]
        nope_tile = tl.load(qk_in + nope_offs, mask=nope_mask, other=0)
        tl.store(qk_out + nope_offs, nope_tile, mask=nope_mask)


# ── Triton mega kernel ─────────────────────────────────────────────────────
@triton.jit(do_not_specialize=["tile_id", "tile_count"])
def mega_rope_siso(
        io_tensors, tile_id, tile_count,
        NUM_TOKENS: tl.constexpr,
        N_H: tl.constexpr,
        HD: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        PAD_N_H: tl.constexpr,
        PAD_HALF: tl.constexpr,
        PAD_NOPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        IS_NEOX_STYLE: tl.constexpr,
):
    if tile_id >= tile_count:
        return
    qk_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    cos_sin_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    pos_ptr = restore_ptr_from_b64(io_tensors + 2, tl.int64)
    qk_out_ptr = restore_ptr_from_b64(io_tensors + 3, tl.bfloat16)
    tile_rope_siso(
        tile_id, tile_count,
        qk_ptr, qk_out_ptr, cos_sin_ptr, pos_ptr,
        NUM_TOKENS, N_H, HD, ROPE_DIM,
        PAD_N_H, PAD_HALF, PAD_NOPE, BLOCK_H, IS_NEOX_STYLE,
    )


# ── Autotune config pruning ─────────────────────────────────────────────────
def _rope_siso_prune(configs, named_args, **kwargs):
    n_h = kwargs["N_H"]
    target_block_h = min(16, n_h)
    pruned = [
        config for config in configs
        if config.kwargs["BLOCK_H"] == target_block_h
    ]
    return pruned if pruned else configs


@megakernel(
    mega_kernel=mega_rope_siso,
    kernel_type=KernelType.TRITON_VEC,
    op_type=OpType.Rope,
    schema_fn=_rope_siso_schema,
    tiling_fn=_rope_siso_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
    ],
    key=["N_H", "HD", "ROPE_DIM"],
    prune_configs_by={"early_config_prune": _rope_siso_prune},
)
@triton.jit
def _rope_siso_swizzle_kernel(
        qk_ptr, qk_out_ptr, cos_sin_ptr, pos_ptr,
        NUM_TOKENS: tl.constexpr,
        N_H: tl.constexpr,
        HD: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        PAD_N_H: tl.constexpr,
        PAD_HALF: tl.constexpr,
        PAD_NOPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        IS_NEOX_STYLE: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = NUM_TOKENS * (N_H // BLOCK_H)
    for tid in range(pid, tile_count, ncore):
        tile_rope_siso(
            tid, tile_count,
            qk_ptr, qk_out_ptr, cos_sin_ptr, pos_ptr,
            NUM_TOKENS, N_H, HD, ROPE_DIM,
            PAD_N_H, PAD_HALF, PAD_NOPE, BLOCK_H, IS_NEOX_STYLE,
        )


# ── Host wrapper (eager launch) ─────────────────────────────────────────────
def _rope_siso_triton(
        qk: Tensor,
        cos_sin_cache: Tensor,
        position: Tensor,
        rope_dim: int = 0,
        is_neox_style: bool = True,
) -> Tensor:
    assert qk.ndim == 3 and qk.is_contiguous(), "qk must be [num_tokens, n_h, hd] contiguous"
    num_tokens, n_h, hd = qk.shape
    rope_dim = rope_dim if rope_dim > 0 else hd
    assert rope_dim <= hd, f"rope_dim {rope_dim} > hd {hd}"
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] >= rope_dim, \
        "cos_sin_cache must be [max_pos, rope_dim] with width >= rope_dim"
    assert position.shape[0] == num_tokens, "position length must match num_tokens"

    qk_out = torch.empty_like(qk)
    NCORE = 24
    grid = (NCORE,)

    _rope_siso_swizzle_kernel[grid](
        qk, qk_out, cos_sin_cache, position,
        NUM_TOKENS=num_tokens, N_H=n_h, HD=hd, ROPE_DIM=rope_dim,
        PAD_N_H=_next_pow2(n_h),
        PAD_HALF=_next_pow2(rope_dim // 2),
        PAD_NOPE=_next_pow2(max(1, hd - rope_dim)),
        IS_NEOX_STYLE=is_neox_style,
    )
    return qk_out


# ── Capture-aware impl ──────────────────────────────────────────────────────
def _impl_rope_siso(
        qk: Tensor,
        cos_sin_cache: Tensor,
        position: Tensor,
        rope_dim: int = 0,
        is_neox_style: bool = True,
) -> Tensor:
    ctx = _get_capture_context()
    if ctx is not None:
        num_tokens, n_h, hd = qk.shape
        effective_rope_dim = rope_dim if rope_dim > 0 else hd
        qk_out = torch.empty_like(qk)
        opnode = OpNode.from_capture(
            op_name="rope_siso",
            inputs=[qk, cos_sin_cache, position],
            outputs=[qk_out],
            kernel_bundle=_rope_siso_swizzle_kernel.kernelBundle,
            is_triton=True,
            # Capture must not launch the eager kernel: graph inputs may only be
            # placeholders at this point.  Consequently there is no previous
            # launch from which MegaWrapper can recover constexprs, so derive
            # the complete mega-kernel configuration directly from the shapes.
            constexprs={
                "NUM_TOKENS": num_tokens,
                "N_H": n_h,
                "HD": hd,
                "ROPE_DIM": effective_rope_dim,
                "PAD_N_H": _next_pow2(n_h),
                "PAD_HALF": _next_pow2(effective_rope_dim // 2),
                "PAD_NOPE": _next_pow2(max(1, hd - effective_rope_dim)),
                "BLOCK_H": min(16, n_h),
                "IS_NEOX_STYLE": is_neox_style,
            },
        )
        return ctx.record(opnode)
    return _rope_siso_triton(qk, cos_sin_cache, position, rope_dim, is_neox_style)
