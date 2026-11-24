#include "pk_kernel_args.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
// #include "catlass/gemm/kernel/grouped_matmul_slice_m.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

#include "grouped_matmul_tile_kernel.hpp"

using namespace Catlass;

using LayoutA = layout::RowMajor;
using LayoutB = layout::nZ;
using LayoutC = layout::RowMajor;

using ArchTag = Arch::AtlasA2;

using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

#define DEFINE_TILED_GROUPEDMATMUL(NAME, \
    L1M, L1N, L1K, L0K, \
    UNIT_FLAG) \
extern "C" __attribute__((noinline)) __aicore__ \
void tiled_grouped_matmul_##NAME##_impl_v2(__gm__ const uint64_t *packedArgs, \
    const pk_runtime::NativeSystemArgs *sysArgs) { \
    auto *ios = (__gm__ uint8_t *)packedArgs; \
    auto *args = pk_runtime::OperatorTiling(sysArgs); \
    const uint16_t tId = sysArgs->blockIdx; \
    const uint16_t tCnt = sysArgs->blockDim; \
 \
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; \
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]); \
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]); \
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(ios_ptr[2]); \
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[3]); \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    unsigned int m = (unsigned int)(args_ptr[0]); \
    unsigned int n = (unsigned int)(args_ptr[1]); \
    unsigned int k = (unsigned int)(args_ptr[2]); \
    unsigned int tileN = (unsigned int)(args_ptr[3]); \
    unsigned int ldn = (unsigned int)(args_ptr[4]); /* full N for NZ layout stride (like BLAS ldb) */ \
    using DispatchPolicy = Gemm::MmadAtlasA2FullLoadA<UNIT_FLAG>; \
    using L1TileShape = GemmShape<L1M, L1N, L1K>; \
    using L0TileShape = GemmShape<L1M, L1N, L0K>; \
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>; \
    using BlockEpilogue = void; \
    using MatmulKernel = Gemm::Kernel::GroupedMatmulSliceM<BlockMmad, BlockEpilogue, BlockScheduler, int32_t>; \
    MatmulKernel gemm_op; \
    GemmCoord problemShape{m, n, k}; \
    LayoutA layoutA{m, k}; \
    LayoutB layoutB= LayoutB::template MakeLayout<BlockMmad::ElementB>(k, ldn); /* Use ldn, not n, for NZ layout stride */ \
    LayoutC layoutC{m, n}; \
    MatmulKernel::Params params{problemShape, tCnt, tId, tileN, ldn, groupList, A, layoutA, B, layoutB, C, layoutC}; \
    gemm_op(params); \
} \
extern "C" __global__ __aicore__ \
void tiled_grouped_matmul_##NAME() { \
    { \
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0); \
        tiled_grouped_matmul_##NAME##_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system); \
    } \
}
// BS16 1k/0.3k 6k/1.5k
// 修改前16.42 19.46
// 6K/1.5K场景L0K 32优于64
// 1K/0.5K场景L0K 64优于32
// 16.00 18.85
DEFINE_TILED_GROUPEDMATMUL(up_gate, 64, 512, 128, 32, false)
DEFINE_TILED_GROUPEDMATMUL(down, 64, 256, 256, 32, false)
// 15.96 18.96
// DEFINE_TILED_GROUPEDMATMUL(up_gate, 64, 512, 128, 32, false)
// DEFINE_TILED_GROUPEDMATMUL(down, 64, 256, 256, 64, false)
// 6K/1.5K场景 UNIT FLAG不开效果更好
// 1K/0.5K场景 启用UNIT FLAG略好，但不明显
// 15.98 18.92
// DEFINE_TILED_GROUPEDMATMUL(up_gate, 64, 512, 128, 32, true)
// DEFINE_TILED_GROUPEDMATMUL(down, 64, 256, 256, 32, true)
// 15.98 18.87
// DEFINE_TILED_GROUPEDMATMUL(up_gate, 64, 384, 128, 32, false)
// DEFINE_TILED_GROUPEDMATMUL(down, 64, 256, 256, 32, false)

#define DEFINE_TILED_GROUPEDMATMUL_MK(NAME) \
extern "C" __attribute__((noinline)) __aicore__ \
void tiled_grouped_matmul_##NAME##_mk_impl_v2(__gm__ const uint64_t *packedArgs, \
    const pk_runtime::NativeSystemArgs *sysArgs) { \
    auto *ios = (__gm__ uint8_t *)packedArgs; \
    auto *args = pk_runtime::OperatorTiling(sysArgs); \
    const uint16_t tId = sysArgs->blockIdx; \
    const uint16_t tCnt = sysArgs->blockDim; \
 \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    unsigned int N = (unsigned int)(args_ptr[1]); \
    unsigned int TN = (unsigned int)(args_ptr[3]); \
    unsigned int ldn = (unsigned int)(args_ptr[4]); \
    unsigned int numGroups = (unsigned int)(args_ptr[5]); \
    unsigned int tileNNum = (N + TN - 1) / TN; \
    unsigned int totalTiles = numGroups * tileNNum; \
    unsigned int perCore = (totalTiles + tCnt - 1) / tCnt; \
    unsigned int start = tId * perCore; \
    unsigned int end = start + perCore; \
    if (end > totalTiles) end = totalTiles; \
    for (unsigned int tid = start; tid < end; tid++) { \
        { \
            const pk_runtime::OperatorCall invocation(args, (uint16_t)tid, (uint16_t)totalTiles); \
            tiled_grouped_matmul_##NAME##_impl_v2((__gm__ const uint64_t *)ios, &invocation.system); \
        } \
    } \
} \
extern "C" __global__ __aicore__ \
void tiled_grouped_matmul_##NAME##_mk() { \
    { \
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0); \
        tiled_grouped_matmul_##NAME##_mk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system); \
    } \
}

DEFINE_TILED_GROUPEDMATMUL_MK(up_gate)
DEFINE_TILED_GROUPEDMATMUL_MK(down)

// ── N-only split variant ──────────────────────────────────────────────────
// Each tile covers ALL experts but only one N-slice.
// Tile count = ceil(N / TN) instead of numExperts * ceil(N / TN).
// The kernel loops over all experts internally, skipping those with currentM==0.

#include "grouped_matmul_nsplit_tile_kernel.hpp"

#define DEFINE_TILED_GROUPEDMATMUL_N_SPLIT(NAME, \
    L1M, L1N, L1K, \
    UNIT_FLAG) \
extern "C" __attribute__((noinline)) __aicore__ \
void tiled_grouped_matmul_##NAME##_nsplit_impl_v2(__gm__ const uint64_t *packedArgs, \
    const pk_runtime::NativeSystemArgs *sysArgs) { \
    auto *ios = (__gm__ uint8_t *)packedArgs; \
    auto *args = pk_runtime::OperatorTiling(sysArgs); \
    const uint16_t tId = sysArgs->blockIdx; \
    const uint16_t tCnt = sysArgs->blockDim; \
 \
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; \
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]); \
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]); \
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(ios_ptr[2]); \
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[3]); \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    unsigned int M  = (unsigned int)(args_ptr[0]); \
    unsigned int N  = (unsigned int)(args_ptr[1]); \
    unsigned int K  = (unsigned int)(args_ptr[2]); \
    unsigned int TN = (unsigned int)(args_ptr[3]); \
    unsigned int ldn = (unsigned int)(args_ptr[4]); \
    unsigned int numGroups = (unsigned int)(args_ptr[5]); \
    using DispatchPolicy = Gemm::MmadAtlasA2FullLoadA<UNIT_FLAG>; \
    using L1TileShape = GemmShape<L1M, L1N, L1K>; \
    using L0TileShape = GemmShape<L1M, L1N, (L1K / 4)>; \
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>; \
    using BlockEpilogue = void; \
    using MatmulKernel = Gemm::Kernel::GroupedMatmulSliceN<BlockMmad, BlockEpilogue, BlockScheduler, int32_t>; \
    MatmulKernel gemm_op; \
    GemmCoord problemShape{M, N, K}; \
    LayoutA layoutA{M, K}; \
    LayoutB layoutB = LayoutB::template MakeLayout<BlockMmad::ElementB>(K, ldn); \
    LayoutC layoutC{M, ldn}; \
    unsigned int tileNNum = (N + TN - 1) / TN; \
    MatmulKernel::Params params{problemShape, numGroups, tId, tileNNum, TN, ldn, \
        groupList, A, layoutA, B, layoutB, C, layoutC}; \
    gemm_op(params); \
} \
extern "C" __global__ __aicore__ \
void tiled_grouped_matmul_##NAME##_nsplit() { \
    { \
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0); \
        tiled_grouped_matmul_##NAME##_nsplit_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system); \
    } \
}

#define DEFINE_TILED_GROUPEDMATMUL_N_SPLIT_MK(NAME) \
extern "C" __attribute__((noinline)) __aicore__ \
void tiled_grouped_matmul_##NAME##_nsplit_mk_impl_v2(__gm__ const uint64_t *packedArgs, \
    const pk_runtime::NativeSystemArgs *sysArgs) { \
    auto *ios = (__gm__ uint8_t *)packedArgs; \
    auto *args = pk_runtime::OperatorTiling(sysArgs); \
    const uint16_t tId = sysArgs->blockIdx; \
    const uint16_t tCnt = sysArgs->blockDim; \
 \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    unsigned int N = (unsigned int)(args_ptr[1]); \
    unsigned int TN = (unsigned int)(args_ptr[3]); \
    unsigned int tileNNum = (N + TN - 1) / TN; \
    unsigned int perCore = (tileNNum + tCnt - 1) / tCnt; \
    unsigned int start = tId * perCore; \
    unsigned int end = start + perCore; \
    if (end > tileNNum) end = tileNNum; \
    for (unsigned int tid = start; tid < end; ++tid) { \
        { \
            const pk_runtime::OperatorCall invocation(args, (uint16_t)tid, (uint16_t)tileNNum); \
            tiled_grouped_matmul_##NAME##_nsplit_impl_v2((__gm__ const uint64_t *)ios, &invocation.system); \
        } \
    } \
} \
extern "C" __global__ __aicore__ \
void tiled_grouped_matmul_##NAME##_nsplit_mk() { \
    { \
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0); \
        tiled_grouped_matmul_##NAME##_nsplit_mk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system); \
    } \
}

DEFINE_TILED_GROUPEDMATMUL_N_SPLIT(up_gate, 16, 32, 384, true)
DEFINE_TILED_GROUPEDMATMUL_N_SPLIT_MK(up_gate)
