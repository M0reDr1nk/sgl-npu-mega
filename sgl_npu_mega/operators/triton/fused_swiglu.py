"""``torch.ops.mk_triton.fused_swiglu`` — Fused SiLU-gated GEMM.

    out = silu(x @ w_gate) * (x @ w_up)
"""

import math
from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.ops import TritonOp, register, CaptureResult, megakernel, restore_ptr_from_b64, KernelType, OpType


# Op types registered locally — the core OpType is an open enum.
SWIGLU = OpType.register("SWIGLU")


def _fused_swiglu_schema():
    from ascendmk_dp import SchemaBuilder, ShapeDimExpr, dim, all, MemoryPool

    sb = SchemaBuilder("fused_swiglu")
    sb.inputs(["x", "w_gate", "w_up"])
    sb.outputs(["out"]).output("out").like(sb.input("x")).shape([
        ShapeDimExpr.tensorDim("x", 0),
        ShapeDimExpr.tensorDim("w_gate", 0),
    ]).poolHint(MemoryPool.Recyclable)
    sb.outputTile("out").tileDims(["m", "n"]).reads("x", [dim("m"), all()]).reads("w_gate", [all(), dim("n")]).reads("w_up", [all(), dim("n")])
    return sb


def _fused_swiglu_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_M = constexprs.get("BLOCK_M", 32)
    BLOCK_N = constexprs.get("BLOCK_N", 128)
    return [{"outputName": "out", "sizes": [BLOCK_M, BLOCK_N]}]


# ── Shared block kernel ──────────────────────────────────────────────────────────

@triton.jit
def tile_fused_swiglu(
    tile_id,
    tile_count,
    X_ptr,
    gate_ptr,
    up_ptr,
    O_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_OFFSET: tl.constexpr,
):
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_blocks = num_m_blocks * num_n_blocks
    if tile_id >= num_blocks:
        return

    m_block_idx, n_block_idx = tile_id // num_n_blocks, tile_id % num_n_blocks

    x_ptr = tl.make_block_ptr(
        X_ptr,
        shape=(M, K),
        strides=(K, 1),
        offsets=(m_block_idx * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    gate_w_ptr = tl.make_block_ptr(
        gate_ptr,
        shape=(N, K),
        strides=(K, 1),
        offsets=(n_block_idx * BLOCK_N, 0),
        block_shape=(BLOCK_N, BLOCK_K),
        order=(1, 0),
    )
    up_w_ptr = tl.make_block_ptr(
        up_ptr,
        shape=(N, K),
        strides=(K, 1),
        offsets=(n_block_idx * BLOCK_N, 0),
        block_shape=(BLOCK_N, BLOCK_K),
        order=(1, 0),
    )

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptr, boundary_check=(0, 1))
        wg = tl.load(gate_w_ptr, boundary_check=(0, 1))
        wu = tl.load(up_w_ptr, boundary_check=(0, 1))

        acc_gate += tl.dot(x, tl.trans(wg), allow_tf32=False)
        acc_up += tl.dot(x, tl.trans(wu), allow_tf32=False)

        x_ptr = tl.advance(x_ptr, (0, BLOCK_K))
        gate_w_ptr = tl.advance(gate_w_ptr, (0, BLOCK_K))
        up_w_ptr = tl.advance(up_w_ptr, (0, BLOCK_K))

    out = (acc_gate * tl.sigmoid(acc_gate)) * acc_up

    o_ptrs = tl.make_block_ptr(
        O_ptr,
        shape=(M, N),
        strides=(N, 1),
        offsets=(m_block_idx * BLOCK_M, n_block_idx * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), boundary_check=(0, 1))


# ── Triton mega kernel ─────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_fused_swiglu_kernel(
    io_tensors,
    tile_id: int,
    tile_count: int,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_OFFSET: tl.constexpr,
):
    X_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    gate_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    up_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
    O_ptr = restore_ptr_from_b64(io_tensors + 3, tl.bfloat16)

    tile_fused_swiglu(
        tile_id, tile_count,
        X_ptr, gate_ptr, up_ptr, O_ptr,
        M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, SWIZZLE_OFFSET,
    )


# ── Triton kernel (autotune + jit) ─────────────────────────────────────────────
@megakernel(
    mega_kernel=mega_fused_swiglu_kernel,
    kernel_type=KernelType.TRITON_MIX,
    op_type=SWIGLU,
    schema_fn=_fused_swiglu_schema,
    tiling_fn=_fused_swiglu_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 32,  'BLOCK_N': 128, 'BLOCK_K': 128, 'SWIZZLE_OFFSET': 3}),
        triton.Config({'BLOCK_M': 16,  'BLOCK_N': 128, 'BLOCK_K': 128, 'SWIZZLE_OFFSET': 3}),
        triton.Config({'BLOCK_M': 1,   'BLOCK_N': 128, 'BLOCK_K': 128, 'SWIZZLE_OFFSET': 3}),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def fused_swiglu_kernel(
    X_ptr,
    gate_ptr,
    up_ptr,
    O_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_OFFSET: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    for tile_id in range(pid, tile_count, ncore):
        tile_fused_swiglu(
            tile_id, tile_count,
            X_ptr, gate_ptr, up_ptr, O_ptr,
            M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, SWIZZLE_OFFSET,
        )


# ── Host wrapper ─────────────────────────────────────────────────────────────
def _fused_swiglu_triton(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
) -> torch.Tensor:
    K = x.shape[-1]
    M = math.prod(x.shape[:-1])
    N = w_gate.shape[0]
    assert w_gate.shape == (N, K) and w_up.shape == (N, K)

    out = torch.empty(M, N, dtype=x.dtype, device=x.device)

    NCORE = 24
    grid = (NCORE,)

    fused_swiglu_kernel[grid](
        x, w_gate, w_up, out,
        M=M, N=N, K=K,
    )
    return out


# ── Capture-aware impl ──────────────────────────────────────────────────────
@register("mk_triton")
class FusedSwigluOp(TritonOp):
    schema = "fused_swiglu(Tensor x, Tensor w_gate, Tensor w_up) -> Tensor"

    def capture(self, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor):
        # Original implementation: also run eager once during capture, keeping behavior unchanged
        _fused_swiglu_triton(x, w_gate, w_up)
        M = math.prod(x.shape[:-1])
        K = x.shape[-1]
        N = w_gate.shape[0]
        x_2d = x.reshape(M, K)
        out_2d = x_2d.new_empty(M, N)
        return CaptureResult(
            inputs=(x_2d, w_gate, w_up),
            outputs=(out_2d,),
            meta=(*x.shape[:-1], N),
        )

    def constexprs(self, *args, **kwargs):
        # The constexprs belong to the @megakernel-wrapped kernel, not the
        # plain Python host wrapper (which has no such attribute).
        return dict(fused_swiglu_kernel.constexprs)

    def reshape(self, recorded, meta):
        return recorded.reshape(meta)

    def eager(self, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor):
        return _fused_swiglu_triton(x, w_gate, w_up)


FusedSwigluOp.bundle = fused_swiglu_kernel.kernelBundle
