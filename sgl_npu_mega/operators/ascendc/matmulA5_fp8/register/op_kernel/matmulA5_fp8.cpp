#include "pk_kernel_args.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "tla/layout.hpp"

#include "mx_batched_matmul_tla.h"

using namespace Catlass;
using namespace tla;

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_fp8_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[4]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    int64_t strideA = static_cast<int64_t>(m) * static_cast<int64_t>(k);
    int64_t strideB = static_cast<int64_t>(k) * static_cast<int64_t>(n);
    int64_t strideC = static_cast<int64_t>(m) * static_cast<int64_t>(n);
    int64_t strideMxScaleA =
        static_cast<int64_t>(m) * static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(k) * MX_SCALE_COPY_GROUP_NUM);
    int64_t strideMxScaleB =
        static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(k) * MX_SCALE_COPY_GROUP_NUM) * static_cast<int64_t>(n);

    GemmCoord problemShape{m, n, k};

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = float32_t;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::zN;
    using LayoutMxScaleB = layout::ColumnMajor;  // Scale B 用 ColumnMajor
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    using DispatchPolicy = Gemm::MmadMx<ArchTag, enableUnitFlag, 16>;
    using L1TileShape = Shape<Int<16>, Int<64>, Int<2048>>;
    using L0TileShape = Shape<Int<16>, Int<64>, Int<512>>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutB>(k, n); 
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutMxScaleB, true>(mxScaleK, n);

    using TileCopy = Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementMxScale, decltype(layoutMxScaleA), ElementMxScale,
        decltype(layoutMxScaleB), ElementC, LayoutC, void>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    if (m > n) {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
        using MatmulKernel = Gemm::Kernel::MxBatchedMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        MatmulKernel::Params params{
                (uint32_t)tId, (uint32_t)tCnt, 
                problemShape, 
                deviceA, layoutA, strideA,
                deviceB, layoutB, strideB,
                deviceMxScaleA, layoutMxScaleA, strideMxScaleA,
                deviceMxScaleB, layoutMxScaleB, strideMxScaleB,
                deviceC, layoutC, strideC};

        MatmulKernel matmulOp;
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    } else {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
        using MatmulKernel = Gemm::Kernel::MxBatchedMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        MatmulKernel::Params params{
                (uint32_t)tId, (uint32_t)tCnt, 
                problemShape,
                deviceA, layoutA, strideA,
                deviceB, layoutB, strideB,
                deviceMxScaleA, layoutMxScaleA, strideMxScaleA,
                deviceMxScaleB, layoutMxScaleB, strideMxScaleB,
                deviceC, layoutC, strideC};

        MatmulKernel matmulOp;
        pk_runtime::OperatorWait(sysArgs);
        matmulOp(params);
    }
}

extern "C" __global__ __aicore__ void tiled_matmulA5_fp8(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmulA5_fp8_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}