"""``torch.ops.mk_triton.silu_mul_up`` — SiLU gating + up-projection fusion."""

import math
from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.capture import OpNode
from blade.graph.capture.registry import _get_capture_context
from .utils import megakernel, restore_ptr_from_b64, KernelType, OpType


def _silu_mul_up_schema():
    from ascendmk_dp import SchemaBuilder, dim, all, MemoryPool

    sb = SchemaBuilder("silu_mul_up")
    sb.inputs(["gate", "up"])
    sb.outputs(["out"]).output("out").shapeLike(sb.input("gate")).poolHint(MemoryPool.Recyclable)
    sb.outputTile("out").tileDims(["m", "n"]).reads("gate", [dim("m"), dim("n")]).reads("up", [dim("m"), dim("n")])
    return sb


def _silu_mul_up_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_M = constexprs.get("BLOCK_M", 1)
    BLOCK_N = constexprs.get("BLOCK_N", 4096)
    return [{"outputName": "out", "sizes": [BLOCK_M, BLOCK_N]}]


# ── Shared block kernel ──────────────────────────────────────────────────────────

@triton.jit
def tile_silu_mul_up(
    tile_id,
    tile_count,
    gate_ptr,
    up_ptr,
    O_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_blocks = num_m_blocks * num_n_blocks
    if tile_id >= num_blocks:
        return

    pid_m = tile_id // num_n_blocks
    pid_n = tile_id % num_n_blocks
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # 边界掩码
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    gate = tl.load(gate_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask)
    up = tl.load(up_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask)

    gate = gate.to(tl.float32)
    gate = gate * tl.sigmoid(gate)
    out = (gate * up.to(tl.float32)).to(up_ptr.dtype.element_ty)
    tl.store(O_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


# ── Triton mega kernel ─────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_silu_mul_up(
    io_tensors,
    tile_id,
    tile_count,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    gate_ptr = restore_ptr_from_b64(io_tensors + 0, tl.bfloat16)
    up_ptr = restore_ptr_from_b64(io_tensors + 1, tl.bfloat16)
    O_ptr = restore_ptr_from_b64(io_tensors + 2, tl.bfloat16)
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_blocks = num_m_blocks * num_n_blocks
    if tile_id >= num_blocks:
        return

    pid_m = tile_id // num_n_blocks
    pid_n = tile_id % num_n_blocks
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # 边界掩码
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    gate = tl.load(gate_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask)
    up = tl.load(up_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask)

    gate = gate.to(tl.float32)
    gate = gate * tl.sigmoid(gate)
    out = (gate * up.to(tl.float32)).to(up_ptr.dtype.element_ty)
    tl.store(O_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)



# ── Triton kernel (autotune + jit) ─────────────────────────────────────────────
def decode_mul_prune(configs, named_args, **kwargs):  
    # 从 named_args 中获取运行时参数 M 的值
    M = kwargs['M']
    pruned_configs = []
    for config in configs:
        block_m = config.kwargs['BLOCK_M']
        if block_m > M:
            continue
        pruned_configs.append(config)
    # 确保至少返回一个配置，否则会出错
    return pruned_configs if pruned_configs else configs


@megakernel(
    mega_kernel=mega_silu_mul_up,
    kernel_type=KernelType.TRITON_VEC,
    op_type=OpType.SWIGLU,
    schema_fn=_silu_mul_up_schema,
    tiling_fn=_silu_mul_up_tiling,
)
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 4096}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 2048}),
        triton.Config({'BLOCK_M': 2,  'BLOCK_N': 1024}),
        triton.Config({'BLOCK_M': 4,  'BLOCK_N': 512}),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64}),
    ],
    key=['M', 'N'],
    prune_configs_by={
        'early_config_prune': decode_mul_prune,
    }
)
@triton.jit
def _silu_mul_up_kernel(
    gate_ptr,
    up_ptr,
    O_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    tile_count = num_m_blocks * num_n_blocks
    for tile_id in range(pid, tile_count, ncore):
        pid_m = tile_id // num_n_blocks
        pid_n = tile_id % num_n_blocks
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        # 边界掩码
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]
        gate = tl.load(gate_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=mask)
        up = tl.load(up_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=mask)

        gate = gate.to(tl.float32)
        gate = gate * tl.sigmoid(gate)
        out = (gate * up.to(tl.float32)).to(up_ptr.dtype.element_ty)
        tl.store(O_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


# ── Host wrapper ─────────────────────────────────────────────────────────────
def _silu_mul_up_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    M = math.prod(gate.shape[:-1])
    N = gate.shape[-1]

    out = torch.empty_like(gate)
    NCORE = 48
    grid = (NCORE,)
    _silu_mul_up_kernel[grid](gate, up, out, M=M, N=N)
    return out


# ── Capture-aware impl ──────────────────────────────────────────────────────
def _impl_silu_mul_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    ctx = _get_capture_context()
    out = _silu_mul_up_triton(gate, up)
    if ctx is not None:
        # print(f"[DEBUG] {_silu_mul_up_kernel.constexprs=}")
        M = math.prod(gate.shape[:-1])
        N = gate.shape[-1]
        gate_2d = gate.reshape(M, N)
        up_2d = up.reshape(M, N)
        out_2d = gate_2d.new_empty(M, N)
        opnode = OpNode.from_capture(
            op_name="silu_mul_up",
            inputs=[gate_2d, up_2d],
            outputs=[out_2d],
            kernel_bundle=_silu_mul_up_kernel.kernelBundle,
            is_triton=True,
            constexprs=dict(_silu_mul_up_kernel.constexprs)
        )
        result_2d = ctx.record(opnode)
        return result_2d.reshape(gate.shape)
    return out