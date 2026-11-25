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

#include "weight_quant_a8w8_grouped_mx_matmul.hpp"

using namespace Catlass;
using namespace tla;

// ============================================================================
// TileShape 配置
// ============================================================================

// LargeN (N大, K小)
struct W8A8GroupedConfigLargeN {
    using L1TileShape = Shape<Int<64>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<64>, Int<256>, Int<128>>;
};

// LargeK (N小, K大)
struct W8A8GroupedConfigLargeK {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<3072>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<512>>;
};

// Balanced (默认配置)
struct W8A8GroupedConfigBalanced {
    using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<256>, Int<128>>;
};

// ============================================================================
// 模板化的 Grouped Matmul 实现 (W8A8)
// ============================================================================
template <typename L1Config, typename WeightLayout, bool CompactExperts>
__aicore__ inline void tiled_grouped_matmul_w8a8_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, 
    uint16_t tId, uint16_t tCnt) {
    
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; 
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]); 
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]); 
    __gm__ uint8_t *deviceGroupList = (__gm__ uint8_t*)(ios_ptr[2]); 
    __gm__ uint8_t *deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[3]); 
    __gm__ uint8_t *deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[4]); 
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[CompactExperts ? 6 : 5]);

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; 
    uint32_t m = (uint32_t)(args_ptr[0]); 
    uint32_t n = (uint32_t)(args_ptr[1]); 
    uint32_t k = (uint32_t)(args_ptr[2]); 
    uint32_t problemCount = (uint32_t)(args_ptr[3]); 
    uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    GemmCoord problemShape{m, n, k};

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    static constexpr uint32_t L1_SCALE_FACTOR_K = 16;
    static constexpr uint32_t L1A_STAGES = 2;
    static constexpr uint32_t L1B_STAGES = 2;
    static constexpr uint32_t L0A_STAGES = 2;
    static constexpr uint32_t L0B_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;

    // w8a8: A 和 B 都是 FP8
    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    using ElementBias = void;

    using ElementGroupList = int64_t;

    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutA = layout::RowMajor;
    using LayoutB = WeightLayout;
    using LayoutMxScaleB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    // 使用模板参数
    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;

    using DispatchPolicyMmad = Gemm::MmadMx<
        ArchTag, enableUnitFlag, L1_SCALE_FACTOR_K, L0C_STAGES, 
        false, L1A_STAGES, L1B_STAGES, L0A_STAGES, L0B_STAGES>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutB>(k, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutMxScaleB, true>(mxScaleK, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);
    
    using TileCopy = Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementMxScale,
        decltype(layoutMxScaleA), ElementMxScale, decltype(layoutMxScaleB), 
        ElementC, LayoutC, ElementBias>;
    
    // 使用模板参数
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicyMmad, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;

    using BlockEpilogue = void;
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel =
        Gemm::Kernel::A8W8GroupedMxMatmul<BlockMmad, BlockEpilogue, BlockScheduler,
                                         ElementGroupList, CompactExperts>;

    typename MatmulKernel::Params params{
        problemShape, problemCount, 
        (uint32_t)tId, (uint32_t)tCnt,
        deviceGroupList, deviceA,        
        layoutA, deviceB, layoutB, deviceMxScaleA,
        layoutMxScaleA, deviceMxScaleB, layoutMxScaleB, deviceC, 
        layoutC};
    if constexpr (CompactExperts) {
        params.ptrActiveExperts = (__gm__ uint8_t *)ios_ptr[5];
    }

    MatmulKernel gemm_op;
    gemm_op(params);
}

// ============================================================================
// 根据 shape 选择配置的入口函数
// ============================================================================
template <typename WeightLayout, bool CompactExperts = false>
__aicore__ inline void RunGroupedMatmulW8A8(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;
    const auto *tiling = (__gm__ const uint64_t *)args;
    const uint32_t n = tiling[1];
    const uint32_t k = tiling[2];

    if (n <= 512 && k >= 2048) {
        tiled_grouped_matmul_w8a8_impl<W8A8GroupedConfigLargeK, WeightLayout, CompactExperts>(
            ios, args, tId, tCnt);
    } else if (n >= 2048 && k <= 512) {
        tiled_grouped_matmul_w8a8_impl<W8A8GroupedConfigLargeN, WeightLayout, CompactExperts>(
            ios, args, tId, tCnt);
    } else {
        tiled_grouped_matmul_w8a8_impl<W8A8GroupedConfigBalanced, WeightLayout, CompactExperts>(
            ios, args, tId, tCnt);
    }
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w8a8_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    RunGroupedMatmulW8A8<layout::nZ>(packedArgs, sysArgs);
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w8a8_nd_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    // SGLang stores each ND expert as [N, K], equivalent to column-major [K, N].
    RunGroupedMatmulW8A8<layout::ColumnMajor, true>(packedArgs, sysArgs);
}

extern "C" __global__ __aicore__
void tiled_grouped_matmul_w8a8()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_grouped_matmul_w8a8_impl_v2(nullptr, &invocation.system);
}

extern "C" __global__ __aicore__
void tiled_grouped_matmul_w8a8_nd()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_grouped_matmul_w8a8_nd_impl_v2(nullptr, &invocation.system);
}
