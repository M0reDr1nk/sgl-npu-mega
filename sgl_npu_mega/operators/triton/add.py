"""``torch.ops.mk_triton.add`` — Triton-backed element-wise addition."""

from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.capture import OpNode
from blade.graph.capture.registry import _get_capture_context
from .utils import megakernel, restore_ptr_from_b64, KernelType, OpType


def _add_schema():
    from ascendmk_dp import SchemaBuilder, dim, MemoryPool

    sb = SchemaBuilder("add")
    sb.inputs(["lhs", "rhs"])
    sb.outputs(["out"]).output("out").shapeLike(sb.input("lhs")).poolHint(MemoryPool.Recyclable)
    sb.outputTile("out").tileDims(["m"]).reads("lhs", [dim("m")]).reads("rhs", [dim("m")])
    return sb


def _add_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_SIZE = constexprs.get("BLOCK_SIZE", 4096)
    return [{"outputName": "out", "sizes": [BLOCK_SIZE]}]


# ── Shared block kernel ──────────────────────────────────────────────────────────

@triton.jit
def tile_add(
    tile_id,
    tile_count,
    lhs_ptr,
    rhs_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    if tile_id >= num_blocks:
        return
    block_start = tile_id * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(lhs_ptr + offsets, mask=mask)
    y = tl.load(rhs_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


# ── Triton mega kernel ─────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_add(
    io_tensors,
    tile_id,
    tile_count,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if tile_id >= tile_count:
        return
    lhs_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    rhs_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    out_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
    tile_add(tile_id, tile_count, lhs_ptr, rhs_ptr, out_ptr, N, BLOCK_SIZE)


# ── Triton kernel (autotune + jit) ─────────────────────────────────────────────
@megakernel(
    mega_kernel=mega_add,
    kernel_type=KernelType.TRITON_VEC,
    op_type=OpType.ELEMENTWISE,
    schema_fn=_add_schema,
    tiling_fn=_add_tiling,
)
@triton.jit
def _add_kernel(
    lhs_ptr,
    rhs_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = tl.cdiv(N, BLOCK_SIZE)
    for tile_id in range(pid, tile_count, ncore):
        tile_add(tile_id, tile_count, lhs_ptr, rhs_ptr, out_ptr, N, BLOCK_SIZE)


# ── Host wrapper ─────────────────────────────────────────────────────────────
def _add_triton(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    assert lhs.shape == rhs.shape
    N = lhs.numel()
    out = torch.empty_like(lhs)
    BLOCK_SIZE=4096
    ncores = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    grid = (ncores,)
    _add_kernel[grid](lhs, rhs, out, N=N, BLOCK_SIZE=BLOCK_SIZE)
    return out


# ── Capture-aware impl ──────────────────────────────────────────────────────
def _impl_add(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    ctx = _get_capture_context()
    out = _add_triton(lhs, rhs)
    if ctx is not None:
        orig_shape = lhs.shape
        N = lhs.numel()
        lhs_1d = lhs.reshape(N)
        rhs_1d = rhs.reshape(N)
        out_1d = lhs_1d.new_empty(N)
        opnode = OpNode.from_capture(
            op_name="add",
            inputs=[lhs_1d, rhs_1d],
            outputs=[out_1d],
            kernel_bundle=_add_kernel.kernelBundle,
            is_triton=True,
        )
        result_1d = ctx.record(opnode)
        return result_1d.reshape(orig_shape)
    return out