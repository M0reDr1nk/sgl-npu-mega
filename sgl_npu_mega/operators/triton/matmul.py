import math
from typing import List, Dict

from torch import Tensor
import torch
import triton
import triton.language as tl

from blade.graph.capture import OpNode
from blade.graph.capture.registry import _get_capture_context
from .utils import megakernel, restore_ptr_from_b64, KernelType, OpType


def _matmul_schema():
    from ascendmk_dp import SchemaBuilder, ShapeDimExpr, dim, all, MemoryPool

    sb = SchemaBuilder("matmul")
    sb.inputs(["A", "B"])
    sb.outputs(["C"]).output("C").like(sb.input("A")).shape([
        ShapeDimExpr.tensorDim("A", 0),
        ShapeDimExpr.tensorDim("B", 0),
    ]).poolHint(MemoryPool.Recyclable)
    sb.outputTile("C").tileDims(["m", "n"]).reads("A", [dim("m"), all()]).reads("B", [dim("n"), all()])
    return sb


def _matmul_tiling(constexprs: Dict, inputs: List[Tensor], outputs: List[Tensor]):
    BLOCK_M = constexprs.get("BLOCK_M", 64)
    BLOCK_N = constexprs.get("BLOCK_N", 128)
    return [{"outputName": "C", "sizes": [BLOCK_M, BLOCK_N]}]


@triton.jit
def tile_matmul(
    tile_id, 
    tile_count,
    A_ptr,          # shape (M, K)
    B_ptr,          # shape (N, K)
    C_ptr,          # shape (M, N)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    num_n_blocks = tl.cdiv(N, BLOCK_N)

    m_block_idx, n_block_idx = tile_id // num_n_blocks, tile_id % num_n_blocks

    offs_m = m_block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_block_idx * BLOCK_N + tl.arange(0, BLOCK_N)

    a_ptr = tl.make_block_ptr(
        A_ptr,
        shape=(M, K),
        strides=(K, 1),
        offsets=(m_block_idx * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_ptr = tl.make_block_ptr(
        B_ptr,
        shape=(N, K),
        strides=(K, 1),
        offsets=(n_block_idx * BLOCK_N, 0),
        block_shape=(BLOCK_N, BLOCK_K),
        order=(1, 0),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptr, boundary_check=(0, 1))
        b = tl.load(b_ptr, boundary_check=(0, 1))
        acc = tl.dot(a, tl.trans(b), acc, allow_tf32=False)

        a_ptr = tl.advance(a_ptr, (0, BLOCK_K))
        b_ptr = tl.advance(b_ptr, (0, BLOCK_K))

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask)


# ── Triton mega kernel ─────────────────────────────────
@triton.jit(do_not_specialize=['tile_id', 'tile_count'])
def mega_matmul_kernel(
    io_tensors, 
    tile_id, 
    tile_count,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, 
    BLOCK_N: tl.constexpr, 
    BLOCK_K: tl.constexpr,
):
    A = io_tensors + 0
    B = io_tensors + 1
    C = io_tensors + 2

    A_ptr = restore_ptr_from_b64(A, tl.bfloat16)
    B_ptr = restore_ptr_from_b64(B, tl.bfloat16)
    C_ptr = restore_ptr_from_b64(C, tl.bfloat16)
    
    tile_matmul(tile_id, tile_count, A_ptr, B_ptr, C_ptr, M, N, K,
                         BLOCK_M, BLOCK_N, BLOCK_K)


# ── Triton kernel (autotune + jit 正确顺序) ─────────────────────────────────
def decode_matmul_prune(configs, named_args, **kwargs):  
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
    mega_kernel=mega_matmul_kernel,
    kernel_type=KernelType.TRITON_CUBE,
    op_type=OpType.MATMUL,
    schema_fn=_matmul_schema,
    tiling_fn=_matmul_tiling,
)
@triton.autotune(
    configs=[
        # triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32,}),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 32,  'BLOCK_N': 128, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 16,  'BLOCK_N': 128, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 64, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 96, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 128, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 192, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 256, 'BLOCK_K': 64,}),
        triton.Config({'BLOCK_M': 1,  'BLOCK_N': 512, 'BLOCK_K': 64,}),
    ],
    key=['M', 'N', 'K'],
    prune_configs_by={
        'early_config_prune': decode_matmul_prune,
    }
)
@triton.jit
def _matmul_swizzle_kernel(
    A_ptr,          # shape (M, K)
    B_ptr,          # shape (N, K)
    C_ptr,          # shape (M, N)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    ncore = tl.num_programs(0)
    tile_count = tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    for tild_id in range(pid, tile_count, ncore):
        tile_matmul(
            tild_id, tile_count,
            A_ptr, B_ptr, C_ptr,
            M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K)

# ── Host wrapper (grid 大小固定为 24) ───────────────────────────────────────

def _matmul_triton(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor|None = None) -> torch.Tensor:
    K = x.shape[-1]
    M = math.prod(x.shape[:-1])
    N = weight.shape[0]
    assert weight.shape == (N, K)
    if out is None:
        out = torch.empty(*x.shape[:-1], N, dtype=x.dtype, device=x.device)

    NCORE = 24               # AI Core 数量固定
    grid = (NCORE,)          # 一维 grid

    _matmul_swizzle_kernel[grid](
        x, weight, out,
        M=M, N=N, K=K,
    )
    return out


# ── Capture-aware impl (保持不变) ──────────────────────────────────────────
def _impl_matmul(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor|None = None) -> torch.Tensor:
    K = x.shape[-1]
    M = math.prod(x.shape[:-1])
    N = weight.shape[0]
    assert weight.shape == (N, K)
    #! capture下必须执行一次获取编译常量
    out = _matmul_triton(x, weight, out)

    ctx = _get_capture_context()
    if ctx is not None:
        x_2d = x.reshape(M, K)
        out_2d = x_2d.new_empty(M, N)
        opnode = OpNode.from_capture(
            op_name="matmul",
            inputs=[x_2d, weight],
            outputs=[out_2d],
            kernel_bundle=_matmul_swizzle_kernel.kernelBundle,
            is_triton=True,
            constexprs=dict(_matmul_swizzle_kernel.constexprs)
        )
        result_2d = ctx.record(opnode)
        return result_2d.reshape(*x.shape[:-1], N)

    return out