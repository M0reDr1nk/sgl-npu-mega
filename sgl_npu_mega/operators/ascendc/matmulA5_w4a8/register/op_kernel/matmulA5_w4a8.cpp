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

#include "a8w4_mx_batched_matmul.hpp"

using namespace Catlass;
using namespace tla;


struct W4A8ConfigN16K256 {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<256>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<128>>;
};

struct W4A8ConfigN16K1024 {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<1024>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<512>>;
};

struct W4A8ConfigN16K2048 {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<2048>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<512>>;
};

struct W4A8ConfigN16K3072 {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<3072>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<512>>;
};

struct W4A8ConfigN32 {
    using L1TileShape = Shape<Int<16>, Int<32>, Int<2048>>;
    using L0TileShape = Shape<Int<16>, Int<32>, Int<512>>;
};

struct W4A8ConfigN64 {
    using L1TileShape = Shape<Int<16>, Int<64>, Int<1024>>;
    using L0TileShape = Shape<Int<16>, Int<64>, Int<256>>;
};

struct W4A8ConfigN128 {
    using L1TileShape = Shape<Int<16>, Int<128>, Int<512>>;
    using L0TileShape = Shape<Int<16>, Int<128>, Int<128>>;
};

// Balanced
struct W4A8ConfigN256 {
    using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<256>, Int<128>>;
};

template <typename L1Config>
__aicore__ inline void tiled_matmulA5_w4a8_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs
){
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
    uint32_t batchCount = (uint32_t)(args_ptr[3]);
    uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    int64_t strideA = static_cast<int64_t>(m) * static_cast<int64_t>(k);
    int64_t strideB = static_cast<int64_t>(CeilDiv<2>(k)) * static_cast<int64_t>(n);
    int64_t strideC = static_cast<int64_t>(m) * static_cast<int64_t>(n);
    int64_t strideMxScaleA =
        static_cast<int64_t>(m) * static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(k) * MX_SCALE_COPY_GROUP_NUM);
    int64_t strideMxScaleB =
        static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(k) * MX_SCALE_COPY_GROUP_NUM) * static_cast<int64_t>(n);

    GemmCoord problemShape{m, n, k};

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementPrologueB = float4_e2m1x2_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    using ElementBias = void;
    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::nZ;
    using LayoutPrologueB = layout::Weight4BitnZ;
    using LayoutMxScaleB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr uint32_t L1_SCALE_FACTOR_K = 16;
    constexpr uint32_t L1A_STAGES = 2;
    constexpr uint32_t L1B_STAGES = 2;
    constexpr uint32_t L0A_STAGES = 2;
    constexpr uint32_t L0B_STAGES = 2;
    constexpr uint32_t L0C_STAGES = 1;
    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;
    using PrologueSrcType = Gemm::GemmType<ElementPrologueB, LayoutPrologueB>;
    using PrologueDstType = Gemm::GemmType<ElementB, LayoutB>;

    using DispatchPolicyMmad = Gemm::MmadA8W4Mx<
        ArchTag, enableUnitFlag, false, L1_SCALE_FACTOR_K, L0C_STAGES, L1A_STAGES, L1B_STAGES, L0A_STAGES, L0B_STAGES>;
    using DispatchPolicyPrologue = Gemm::MxA8W4Prologue<ArchTag, L1B_STAGES>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutPrologueB = tla::MakeLayout<ElementPrologueB, LayoutPrologueB>(k, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutMxScaleB, true>(mxScaleK, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);

    using TileCopy = Gemm::Tile::PackedMxA8W4TileCopyTla<
        ArchTag, ElementA, LayoutA, ElementPrologueB, LayoutPrologueB, ElementB, LayoutB, ElementMxScale,
        decltype(layoutMxScaleA), ElementMxScale, decltype(layoutMxScaleB), ElementC, LayoutC, ElementBias, false,
        Gemm::Tile::ScaleGranularity::PER_TENSOR>;
    using BlockMmad = Gemm::Block::BlockMmadA8W4Mx<
        DispatchPolicyMmad, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockPrologue =
        Gemm::Block::BlockPrologue<DispatchPolicyPrologue, PrologueSrcType, PrologueDstType, L1TileShape, TileCopy>;
    using BlockEpilogue = void;
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel =
        Gemm::Kernel::A8W4MxBatchedMatmul<BlockMmad, BlockPrologue, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Params params{
            batchCount, 
            (uint32_t)tId, (uint32_t)tCnt, 
            problemShape, 
            deviceA, layoutA, strideA,
            deviceB, layoutPrologueB, strideB,
            deviceMxScaleA, layoutMxScaleA, strideMxScaleA,
            deviceMxScaleB, layoutMxScaleB, strideMxScaleB,
            deviceC, layoutC, strideC};

    MatmulKernel matmulOp;
    pk_runtime::OperatorWait(sysArgs);
    matmulOp(params);
}

// 根据 shape 选择配置
extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_w4a8_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    uint32_t batchCount = (uint32_t)(args_ptr[3]);
    uint32_t tm = (uint32_t)(args_ptr[4]);
    uint32_t tn = (uint32_t)(args_ptr[5]);
    
    // 应该以实际tile大小选kernel进行分发
    if (tn == 16) {
        if (k <= 256) {
            tiled_matmulA5_w4a8_impl<W4A8ConfigN16K256>(ios, args, tId, tCnt, sysArgs);
        } else {
            if (k % 3072 == 0) {
                tiled_matmulA5_w4a8_impl<W4A8ConfigN16K3072>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 2048 == 0) {
                tiled_matmulA5_w4a8_impl<W4A8ConfigN16K2048>(ios, args, tId, tCnt, sysArgs);
            } else if (k % 1024 == 0) {
                tiled_matmulA5_w4a8_impl<W4A8ConfigN16K1024>(ios, args, tId, tCnt, sysArgs);
            } else {
                tiled_matmulA5_w4a8_impl<W4A8ConfigN16K1024>(ios, args, tId, tCnt, sysArgs);
            }
        }
    } else if (tn == 32) {
        tiled_matmulA5_w4a8_impl<W4A8ConfigN32>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 64) {
        tiled_matmulA5_w4a8_impl<W4A8ConfigN64>(ios, args, tId, tCnt, sysArgs);
    } else if (tn == 128) {
        tiled_matmulA5_w4a8_impl<W4A8ConfigN128>(ios, args, tId, tCnt, sysArgs);
    } else {
        if (k % 256 == 0){
            tiled_matmulA5_w4a8_impl<W4A8ConfigN256>(ios, args, tId, tCnt, sysArgs);
        } else if (k % 128 == 0) {
            tiled_matmulA5_w4a8_impl<W4A8ConfigN128>(ios, args, tId, tCnt, sysArgs);
        } else {
            tiled_matmulA5_w4a8_impl<W4A8ConfigN256>(ios, args, tId, tCnt, sysArgs);
        }
    }
}

extern "C" __global__ __aicore__ void tiled_matmulA5_w4a8(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmulA5_w4a8_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}
