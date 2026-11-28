"""RoPE followed by per-head FP8 dynamic quantization for the DSA indexer.

The BF16 rounding between RoPE and quantization is intentional: it matches
``rope_siso -> dynamic_quant_v2`` without materializing the BF16 intermediate.
Quantization is asymmetric, as in the existing dynamic_quant_v2 default.
"""

import torch
import triton
import triton.language as tl

from blade.graph.ops import TritonOp, register, CaptureResult, KernelType, OpType, megakernel, restore_ptr_from_b64


# Op types registered locally — the core OpType is an open enum.
Rope = OpType.register("Rope")


def _rope_dynamic_quant_schema():
    from ascendmk_dp import MemoryPool, SchemaBuilder, ShapeDimExpr, all, dim
    from ascendmk_rt import DType

    sb = SchemaBuilder("rope_dynamic_quant")
    sb.inputs(["qk", "cos_sin_cache", "position"])
    sb.outputs(["quantized", "scale"])
    sb.output("quantized").shapeLike(sb.input("qk")).dtype(
        DType.FP8_E4M3
    ).poolHint(MemoryPool.Recyclable)
    sb.output("scale").shape([
        ShapeDimExpr.tensorDim("qk", 0), ShapeDimExpr.tensorDim("qk", 1),
    ]).dtype(DType.F32).poolHint(MemoryPool.Recyclable)
    for name, axes in (("quantized", ["token", "head", "dim"]),
                       ("scale", ["token", "head"])):
        sb.outputTile(name).tileDims(axes).reads(
            "qk", [dim("token"), dim("head"), all()]
        ).reads("cos_sin_cache", [all(), all()]).reads("position", [dim("token")])
    return sb


def _rope_dynamic_quant_tiling(constexprs, inputs, outputs):
    heads = constexprs["BLOCK_H"]
    return [
        {"outputName": "quantized", "sizes": [1, heads, constexprs["HD"]]},
        {"outputName": "scale", "sizes": [1, heads]},
    ]


@triton.jit
def _cann_divide(a, b):
    # Match AscendC MicroAPI::Div(precisionMode=true), DivPrecisionImpl:
    # select the quotient or either adjacent FP32 value by its FMA residual.
    # This backend lowers tl.div_rn to hardware vdiv without that correction;
    # one FP32 ULP can change the eventual FP8 round-to-nearest result.
    quotient = tl.div_rn(a, b)
    bits = quotient.to(tl.int32, bitcast=True)
    previous = (bits - 1).to(tl.float32, bitcast=True)
    following = (bits + 1).to(tl.float32, bitcast=True)
    # Scale tiny numerators before evaluating residuals, as CANN does, to
    # avoid underflow. 127/23 are the FP32 exponent bias/mantissa width.
    exponent = ((a.to(tl.int32, bitcast=True) >> 23) & 255) - 127
    shift = tl.maximum(-64 - exponent, 0)
    factor = ((shift + 127) << 23).to(tl.float32, bitcast=True)
    scaled_a = a * factor
    neg_b = -(b * factor)
    residual = tl.abs(tl.fma(quotient, neg_b, scaled_a))
    previous_residual = tl.abs(tl.fma(previous, neg_b, scaled_a))
    following_residual = tl.abs(tl.fma(following, neg_b, scaled_a))
    prefer_original = residual < previous_residual
    best = tl.where(prefer_original, quotient, previous)
    best_residual = tl.where(prefer_original, residual, previous_residual)
    best = tl.where(following_residual < best_residual, following, best)
    return tl.where((tl.abs(quotient) < float("inf")) & (quotient != 0), best, quotient)


@triton.jit
def _quantize(x, scale, offset):
    value = _cann_divide(x, scale[:, None]) + offset[:, None]
    # AscendC's saturating FP32->E4M3 cast maps NaN to zero. In particular,
    # constant rows keep scale=0 and produce zero FP8 rather than NaN.
    value = tl.where(value == value, value, 0.0)
    value = tl.clamp(value, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    return value.to(tl.float8e4nv)


@triton.jit
def tile_rope_dynamic_quant(
    tile_id, qk_ptr, cos_sin_ptr, pos_ptr, quant_ptr, scale_ptr,
    NUM_TOKENS: tl.constexpr, N_H: tl.constexpr, HD: tl.constexpr,
    ROPE_DIM: tl.constexpr, CACHE_STRIDE: tl.constexpr,
    BLOCK_H: tl.constexpr, PAD_HALF: tl.constexpr, PAD_NOPE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr, NATIVE_C8: tl.constexpr,
):
    head_blocks: tl.constexpr = tl.cdiv(N_H, BLOCK_H)
    token = tile_id // head_blocks
    heads = (tile_id % head_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid_heads = heads < N_H
    row_offsets = (token.to(tl.int64) * N_H + heads[:, None]) * HD
    half: tl.constexpr = ROPE_DIM // 2
    cols = tl.arange(0, PAD_HALF)
    valid = valid_heads[:, None] & (cols[None, :] < half)
    pos = tl.load(pos_ptr + token).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * CACHE_STRIDE + cols, cols < half, other=0).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * CACHE_STRIDE + half + cols, cols < half, other=0).to(tl.float32)
    if IS_NEOX_STYLE:
        first = cols
        second = cols + half
    else:
        first = 2 * cols
        second = first + 1
    x1 = tl.load(qk_ptr + row_offsets + first[None, :], valid, other=0).to(tl.float32)
    x2 = tl.load(qk_ptr + row_offsets + second[None, :], valid, other=0).to(tl.float32)
    # Keep exactly the original RoPE expressions and BF16 store rounding.
    y1 = (x1 * cos[None, :] - x2 * sin[None, :]).to(tl.bfloat16).to(tl.float32)
    y2 = (x2 * cos[None, :] + x1 * sin[None, :]).to(tl.bfloat16).to(tl.float32)
    if HD > ROPE_DIM:
        tail = tl.arange(0, PAD_NOPE)
        tail_mask = valid_heads[:, None] & (tail[None, :] < HD - ROPE_DIM)
        nope = tl.load(qk_ptr + row_offsets + ROPE_DIM + tail[None, :], tail_mask, other=0).to(tl.float32)
    if NATIVE_C8:
        # Native SFA rotates adjacent pairs, then applies BF16 H128/sqrt(128)
        # before symmetric FP8 quantization. Prefix keys already use this basis.
        rotated = tl.reshape(tl.join(y1, y2), (BLOCK_H, 64))
        mixed = tl.reshape(tl.permute(tl.join(rotated, nope), (0, 2, 1)), (BLOCK_H, 128))
        full_cols = tl.arange(0, 128)
        for stage in tl.static_range(7):
            bit = 1 << stage
            indices = tl.broadcast_to((full_cols ^ bit)[None, :], (BLOCK_H, 128))
            partner = tl.gather(mixed, indices, axis=1)
            mixed = tl.where((full_cols[None, :] & bit) == 0, mixed + partner, partner - mixed)
        # This is BF16(1/sqrt(128)), matching native's BF16 matrix.
        mixed = (mixed * 0.08837890625).to(tl.bfloat16).to(tl.float32)
        scale = tl.max(tl.abs(mixed), 1) * (1.0 / 448.0)
        offset = tl.full((BLOCK_H,), 0.0, tl.float32)
        quantized = _quantize(mixed, scale, offset)
        tl.store(quant_ptr + row_offsets + full_cols[None, :], quantized, valid_heads[:, None])
    else:
        row_max = tl.max(tl.where(cols[None, :] < half, tl.maximum(y1, y2), -float("inf")), 1)
        row_min = tl.min(tl.where(cols[None, :] < half, tl.minimum(y1, y2), float("inf")), 1)
        if HD > ROPE_DIM:
            row_max = tl.maximum(row_max, tl.max(tl.where(tail[None, :] < HD - ROPE_DIM, nope, -float("inf")), 1))
            row_min = tl.minimum(row_min, tl.min(tl.where(tail[None, :] < HD - ROPE_DIM, nope, float("inf")), 1))
        # Match DynamicQuantV2Op::ComputeAsymVF; preserve zero-scale behavior.
        scale = (row_max - row_min) * (1.0 / 896.0)
        offset = 448.0 - _cann_divide(row_max, scale)
        q1 = _quantize(y1, scale, offset)
        q2 = _quantize(y2, scale, offset)
        if IS_NEOX_STYLE:
            tl.store(quant_ptr + row_offsets + first[None, :], q1, valid)
            tl.store(quant_ptr + row_offsets + second[None, :], q2, valid)
        else:
            quant_rope = tl.reshape(tl.join(q1, q2), (BLOCK_H, 2 * PAD_HALF))
            rope_cols = tl.arange(0, 2 * PAD_HALF)
            tl.store(quant_ptr + row_offsets + rope_cols[None, :], quant_rope,
                     valid_heads[:, None] & (rope_cols[None, :] < ROPE_DIM))
        if HD > ROPE_DIM:
            tl.store(quant_ptr + row_offsets + ROPE_DIM + tail[None, :],
                     _quantize(nope, scale, offset), tail_mask)
    tl.store(scale_ptr + token * N_H + heads, scale, valid_heads)


@triton.jit(do_not_specialize=["tile_id", "tile_count"])
def mega_rope_dynamic_quant(
    io_tensors, tile_id, tile_count,
    NUM_TOKENS: tl.constexpr, N_H: tl.constexpr, HD: tl.constexpr,
    ROPE_DIM: tl.constexpr, CACHE_STRIDE: tl.constexpr,
    BLOCK_H: tl.constexpr, PAD_HALF: tl.constexpr, PAD_NOPE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr, NATIVE_C8: tl.constexpr,
):
    if tile_id >= tile_count:
        return
    qk = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    cache = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    position = restore_ptr_from_b64(io_tensors + 2, tl.int64)
    quant = restore_ptr_from_b64(io_tensors + 3, tl.float8e4nv)
    scale = restore_ptr_from_b64(io_tensors + 4, tl.float32)
    tile_rope_dynamic_quant(
        tile_id, qk, cache, position, quant, scale,
        NUM_TOKENS, N_H, HD, ROPE_DIM, CACHE_STRIDE, BLOCK_H, PAD_HALF, PAD_NOPE, IS_NEOX_STYLE, NATIVE_C8,
    )


@megakernel(
    mega_kernel=mega_rope_dynamic_quant,
    kernel_type=KernelType.TRITON_VEC,
    op_type=Rope,
    schema_fn=_rope_dynamic_quant_schema,
    tiling_fn=_rope_dynamic_quant_tiling,
)
@triton.jit
def _rope_dynamic_quant_kernel(
    qk, cache, position, quant, scale,
    NUM_TOKENS: tl.constexpr, N_H: tl.constexpr, HD: tl.constexpr,
    ROPE_DIM: tl.constexpr, CACHE_STRIDE: tl.constexpr,
    BLOCK_H: tl.constexpr, PAD_HALF: tl.constexpr, PAD_NOPE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr, NATIVE_C8: tl.constexpr,
):
    for tile_id in range(tl.program_id(0), NUM_TOKENS * tl.cdiv(N_H, BLOCK_H), tl.num_programs(0)):
        tile_rope_dynamic_quant(
            tile_id, qk, cache, position, quant, scale,
            NUM_TOKENS, N_H, HD, ROPE_DIM, CACHE_STRIDE, BLOCK_H, PAD_HALF, PAD_NOPE, IS_NEOX_STYLE, NATIVE_C8,
        )


def _rope_dynamic_quant_prepare(qk, cos_sin_cache, position, rope_dim, is_neox_style, native_c8):
    """Shared validation + output allocation + constexpr derivation."""
    if qk.ndim != 3 or not qk.is_contiguous() or qk.dtype != torch.bfloat16:
        raise ValueError("rope_dynamic_quant expects contiguous BF16 [tokens, heads, head_dim]")
    tokens, heads, hd = qk.shape
    rope_dim = rope_dim if rope_dim > 0 else hd
    if heads < 1 or not 0 < rope_dim <= hd or rope_dim % 2:
        raise ValueError("rope_dim must be positive, even and no larger than head_dim")
    if native_c8 and (hd != 128 or rope_dim != 64 or is_neox_style):
        raise ValueError("native_c8 requires head_dim=128, rope_dim=64 and interleaved input RoPE")
    if (cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] < rope_dim
            or not cos_sin_cache.is_contiguous() or cos_sin_cache.dtype != torch.bfloat16):
        raise ValueError("cos_sin_cache must be contiguous BF16 [max_position, >=rope_dim]")
    if position.shape != (tokens,) or position.dtype != torch.int64 or not position.is_contiguous():
        raise ValueError("position must be contiguous INT64 [tokens]")
    if qk.device != cos_sin_cache.device or qk.device != position.device:
        raise ValueError("rope_dynamic_quant inputs must be on the same device")
    rows = tokens * heads
    quant = torch.empty(qk.shape, dtype=torch.float8_e4m3fn, device=qk.device)
    scale = torch.empty((tokens, heads), dtype=torch.float32, device=qk.device)
    # These short row reductions are dispatch-bound. Group heads instead of
    # filling every vector lane: one tile per eight lanes, capped at 16 heads
    # to bound the vector working set. On 64 lanes this selects 4 heads for
    # [1, 32, 128] and 16 heads for [8, 32, 128]; single-head K is unchanged.
    cores = torch.npu.get_device_properties(qk.device).multi_processor_count
    target_tiles = max(1, cores // 8)
    block_h = min(16, triton.next_power_of_2(heads),
                  triton.next_power_of_2(triton.cdiv(rows, target_tiles)))
    if native_c8:
        # Ascend's regbase lowering rejects the size-one leading dimension
        # in this gather butterfly. Keep two masked lanes for single-head K.
        block_h = max(2, block_h)
    constexprs = dict(
        NUM_TOKENS=tokens, N_H=heads, HD=hd, ROPE_DIM=rope_dim,
        CACHE_STRIDE=cos_sin_cache.shape[1], BLOCK_H=block_h,
        PAD_HALF=triton.next_power_of_2(rope_dim // 2),
        PAD_NOPE=triton.next_power_of_2(max(1, hd - rope_dim)),
        IS_NEOX_STYLE=is_neox_style, NATIVE_C8=native_c8,
    )
    return quant, scale, constexprs, cores, block_h


@register("mk_triton")
class RopeDynamicQuantOp(TritonOp):
    schema = ("rope_dynamic_quant(Tensor qk, Tensor cos_sin_cache, Tensor position, "
              "int rope_dim=0, bool is_neox_style=True, bool native_c8=False) -> (Tensor, Tensor)")

    def __call__(self, qk, cos_sin_cache, position, rope_dim=0, is_neox_style=True, native_c8=False):
        # Empty batches return allocated empty outputs without launching or
        # recording a degenerate node (BaseOp.__call__ would always record).
        if qk.shape[0] * qk.shape[1] == 0:
            return self.eager(
                qk, cos_sin_cache, position, rope_dim, is_neox_style, native_c8
            )
        return super().__call__(
            qk, cos_sin_cache, position, rope_dim, is_neox_style, native_c8
        )

    def capture(self, qk, cos_sin_cache, position, rope_dim=0, is_neox_style=True, native_c8=False):
        # Capture must not launch the eager kernel: graph inputs may only be
        # placeholders at this point.  Consequently there is no previous launch
        # from which MegaWrapper can recover constexprs, so derive the complete
        # mega-kernel configuration directly from the shapes.
        quant, scale, constexprs, cores, block_h = _rope_dynamic_quant_prepare(
            qk, cos_sin_cache, position, rope_dim, is_neox_style, native_c8)
        self._capture_constexprs = constexprs
        return CaptureResult(
            inputs=(qk, cos_sin_cache, position),
            outputs=(quant, scale),
        )

    def constexprs(self, *args, **kwargs):
        return getattr(self, "_capture_constexprs", {})

    def reshape(self, recorded, meta):
        return recorded

    def eager(self, qk, cos_sin_cache, position, rope_dim=0, is_neox_style=True, native_c8=False):
        quant, scale, constexprs, cores, block_h = _rope_dynamic_quant_prepare(
            qk, cos_sin_cache, position, rope_dim, is_neox_style, native_c8)
        tokens, heads = qk.shape[0], qk.shape[1]
        if tokens * heads == 0:
            # Old behavior: empty inputs return the allocated outputs without
            # launching a (degenerate) grid.
            return quant, scale
        grid = (min(cores, tokens * triton.cdiv(heads, block_h)),)
        _rope_dynamic_quant_kernel[grid](qk, cos_sin_cache, position, quant, scale, **constexprs)
        return quant, scale


RopeDynamicQuantOp.bundle = _rope_dynamic_quant_kernel.kernelBundle
