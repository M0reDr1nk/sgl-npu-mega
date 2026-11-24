#include "pk_kernel_args.h"
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <array>
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"

#include "tla/layout.hpp"

#include "strided_batched_matmul_tla.hpp"

using namespace Catlass;
using namespace tla;


constexpr bool transA = true;
constexpr bool transB = false;
constexpr bool transC = true;

extern "C" __attribute__((noinline)) __aicore__ 
void tiled_matmul_transpose_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; 
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]); 
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]); 
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[2]);

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; 
    uint32_t m = (uint32_t)(args_ptr[0]); 
    uint32_t n = (uint32_t)(args_ptr[1]); 
    uint32_t k = (uint32_t)(args_ptr[2]); 
    uint32_t batchCount = (uint32_t)(args_ptr[3]); 

    int64_t lda{-1};
    int64_t ldb{-1};
    int64_t ldc{-1};
    // stride between batches
    int64_t strideA{-1};
    int64_t strideB{-1};
    int64_t strideC{-1};

    lda = transA ? static_cast<int64_t>(batchCount) * k : static_cast<int64_t>(k);
    strideA = transA ? static_cast<int64_t>(k) : static_cast<int64_t>(m) * lda;

    ldb = transB ? static_cast<int64_t>(batchCount) * n : static_cast<int64_t>(n);
    strideB = transB ? static_cast<int64_t>(n) : static_cast<int64_t>(k) * ldb;

    ldc = transC ? static_cast<int64_t>(batchCount) * n : static_cast<int64_t>(n);
    strideC = transC ? static_cast<int64_t>(n) : static_cast<int64_t>(m) * ldc;

    GemmCoord problemShape{m, n, k};

    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementC = bfloat16_t;

    using ElementGroupList = int64_t;

    // basic layout
    auto layoutA = tla::MakeLayout(tla::MakeShape(batchCount, m, k), tla::MakeStride(strideA, lda, tla::Int<1>{}));
    auto layoutB = tla::MakeLayout(tla::MakeShape(batchCount, k, n), tla::MakeStride(strideB, ldb, tla::Int<1>{}));
    auto layoutC = tla::MakeLayout(tla::MakeShape(batchCount, m, n), tla::MakeStride(strideC, ldc, tla::Int<1>{}));

    // Capacity in elements (last element offset + 1)
    int64_t capA = static_cast<int64_t>(layoutA(tla::MakeCoord(batchCount - 1, m - 1, k - 1))) + 1;
    int64_t capB = static_cast<int64_t>(layoutB(tla::MakeCoord(batchCount - 1, k - 1, n - 1))) + 1;
    int64_t capC = static_cast<int64_t>(layoutC(tla::MakeCoord(batchCount - 1, m - 1, n - 1))) + 1;

    size_t lenA = static_cast<size_t>(capA);
    size_t lenB = static_cast<size_t>(capB);
    size_t lenC = static_cast<size_t>(capC);

    size_t sizeA = lenA * sizeof(ElementA);
    size_t sizeB = lenB * sizeof(ElementB);
    size_t sizeC = lenC * sizeof(ElementC);

    using ArchTag = Arch::Ascend950;
    using DispatchPolicy = Gemm::MmadPingpongTlaV2<ArchTag, true>;
    using L1TileShape = Shape<_64, _256, _256>;
    using L0TileShape = Shape<_64, _256, _64>;

    using TileCopy =
        Gemm::Tile::PackedTileCopyTla<ArchTag, ElementA, layout::RowMajor, ElementB, layout::RowMajor, ElementC, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    if (problemShape.m() > problemShape.n()) {
        // Swizzle offset is 3 and direction is 0.
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

        // kernel level
        using MatmulKernel = Gemm::Kernel::StridedBatchedMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;

        MatmulKernel matmulOp;
        typename MatmulKernel::Params params{
            batchCount, (uint32_t)tId, (uint32_t)tCnt, 
            problemShape, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC};
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    } else {
        // Swizzle offset is 3 and direction is 1.
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
        // kernel level
        using MatmulKernel = Gemm::Kernel::StridedBatchedMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;

        MatmulKernel matmulOp;
        typename MatmulKernel::Params params{
            batchCount, (uint32_t)tId, (uint32_t)tCnt, 
            problemShape, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC};
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    }
} 

extern "C" __global__ __aicore__ 
void tiled_matmul_transpose() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_matmul_transpose_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}