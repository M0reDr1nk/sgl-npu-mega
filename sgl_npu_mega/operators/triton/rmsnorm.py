"""``torch.ops.mk_triton.rms_norm`` — Triton-backed RMS normalization."""
import math
from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.ops import TritonOp, register, CaptureResult, megakernel, restore_ptr_from_b64, KernelType, OpType


# Op types registered locally — the core OpType is an open enum.
RMSNorm = OpType.register("RMSNorm")


def _rmsnorm_schema():
    from ascendmk_dp import SchemaBuilder, dim, all, MemoryPool

    sb = SchemaBuilder("rmsnorm")
    sb.inputs(["x", "gamma"])
    sb.outputs(["y"]).output("y").shapeLike(sb.input("x")).poolHint(MemoryPool.Recyclable)
    sb.outputTile("y").tileDims(["m", "n"]).reads("x", [dim("m"), all()]).reads("gamma", [all()])
    return sb


def _rmsnorm_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    return [{"outputName": "y", "sizes": [1, inputs[0].shape[-1]]}]


# ── Shared block kernel ──────────────────────────────────────────────────────────

@triton.jit
def tile_rmsnorm(
    tile_id,
    tile_count,
    X_ptr,
    W_ptr,
    Y_ptr,
    M: tl.constexpr,
    EPS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Avoid an early return: the shared JIT helper must remain inlineable.
    if tile_id < M:
        row = tile_id
        offs_n = tl.arange(0, BLOCK_N)
        square_sum = tl.zeros((1,), dtype=tl.float32)

        for n_start in range(0, N, BLOCK_N):
            cols = n_start + offs_n
            mask = cols < N
            x = tl.load(X_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
            square_sum += tl.sum(x * x)

        rms = tl.rsqrt(square_sum / N + EPS)

        for n_start in range(0, N, BLOCK_N):
            cols = n_start + offs_n
            mask = cols < N
            x = tl.load(X_ptr + row * N + cols, mask=mask, other=0.0)
            w = tl.load(W_ptr + cols, mask=mask, other=0.0)
            y = w * (x * rms)
            tl.store(Y_ptr + row * N + cols, y, mask=mask)


# ── Triton mega kernel ─────────────────────────────────────────────────────────

@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_rmsnorm(
    io_tensors,
    tile_id,
    tile_count,
    M: tl.constexpr,
    EPS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if tile_id < tile_count:
        X_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
        W_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
        Y_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
        tile_rmsnorm(tile_id, tile_count, X_ptr, W_ptr, Y_ptr, M, EPS, N, BLOCK_N)


# ── Triton kernel (autotune + jit) ─────────────────────────────────────────────
@megakernel(
    mega_kernel=mega_rmsnorm,
    kernel_type=KernelType.TRITON_VEC,
    op_type=RMSNorm,
    schema_fn=_rmsnorm_schema,
    tiling_fn=_rmsnorm_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': 4096}),
        triton.Config({'BLOCK_N': 2048}),
        triton.Config({'BLOCK_N': 1024}),
    ],
    key=['N'],
)
@triton.jit
def _rmsnorm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    M: tl.constexpr,
    EPS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = M
    for tile_id in range(pid, tile_count, ncore):
        tile_rmsnorm(tile_id, tile_count, X_ptr, W_ptr, Y_ptr, M, EPS, N, BLOCK_N)


# ── Host wrapper ─────────────────────────────────────────────────────────────

def _rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    assert x.dim() >= 2
    M = math.prod(x.shape[:-1])
    N = x.shape[-1]
    out = torch.empty_like(x)
    grid = (M,)
    _rmsnorm_kernel[grid](x, weight, out, M=M, N=N, EPS=eps)
    return out


# ── Capture-aware impl ──────────────────────────────────────────────────────

@register("mk_triton")
class RmsNormOp(TritonOp):
    schema = "rms_norm(Tensor x, Tensor weight, float eps) -> Tensor"

    def capture(self, x: torch.Tensor, weight: torch.Tensor, eps: float):
        # Original implementation: also run eager once during capture, keeping behavior unchanged
        _rmsnorm_triton(x, weight, eps)
        M = math.prod(x.shape[:-1])
        N = x.shape[-1]
        x_2d = x.reshape(M, N)
        out_2d = x_2d.new_empty(M, N)
        return CaptureResult(
            inputs=(x_2d, weight),
            outputs=(out_2d,),
            # Preserve the pre-migration OpNode name: the old impl recorded
            # op_name="rmsnorm" (not the schema-derived "rms_norm"). Renaming
            # would change op_reg_name/SessionOpDesc keys at runtime.
            options={"op_name": "rmsnorm"},
            meta=x.shape,
        )

    def constexprs(self, *args, **kwargs):
        return dict(_rmsnorm_kernel.constexprs)

    def reshape(self, recorded, meta):
        return recorded.reshape(meta)

    def eager(self, x: torch.Tensor, weight: torch.Tensor, eps: float):
        return _rmsnorm_triton(x, weight, eps)


RmsNormOp.bundle = _rmsnorm_kernel.kernelBundle
