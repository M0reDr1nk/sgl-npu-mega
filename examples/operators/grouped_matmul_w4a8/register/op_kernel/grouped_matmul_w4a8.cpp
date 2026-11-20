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

#include "weight_quant_a8w4_grouped_mx_matmul.hpp"

using namespace Catlass;
using namespace tla;

// ============================================================================
// TileShape 配置
// ============================================================================

// LargeN (N大, K小)
struct W4A8GroupedConfigLargeN {
    using L1TileShape = Shape<Int<64>, Int<512>, Int<128>>;
    using L0TileShape = Shape<Int<64>, Int<512>, Int<64>>;
};

// LargeK (N小, K大)
struct W4A8GroupedConfigLargeK {
    using L1TileShape = Shape<Int<16>, Int<16>, Int<3072>>;
    using L0TileShape = Shape<Int<16>, Int<16>, Int<512>>;
};

// Balanced
struct W4A8GroupedConfigBalanced {
    using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<256>, Int<128>>;
};

// ============================================================================
// 模板化的 Grouped Matmul 实现
// ============================================================================
template <typename L1Config>
__aicore__ inline void tiled_grouped_matmul_w4a8_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, 
    uint16_t tId, uint16_t tCnt) {
    
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; 
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]); 
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]); 
    __gm__ uint8_t *deviceGroupList = (__gm__ uint8_t*)(ios_ptr[2]); 
    __gm__ uint8_t *deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[3]); 
    __gm__ uint8_t *deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[4]); 
    __gm__ uint8_t *expert_depend = (__gm__ uint8_t*)(ios_ptr[5]); // unused
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[6]);
    __gm__ uint8_t *expert = (__gm__ uint8_t*)(ios_ptr[7]); // unused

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

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementPrologueB = float4_e2m1x2_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    using ElementBias = void;

    using ElementGroupList = int64_t;

    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    // basic layout
    using LayoutA = layout::RowMajor;
    using LayoutB = layout::nZ;
    using LayoutPrologueB = layout::Weight4BitnZ;
    using LayoutMxScaleB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    static constexpr uint32_t MX_k_ALIGN = 2;
    static constexpr uint32_t SIZE_MAGNIFICATION = 2;

    // shape & type - 使用模板参数
    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;
    
    using PrologueSrcType = Gemm::GemmType<ElementPrologueB, LayoutPrologueB>;
    using PrologueDstType = Gemm::GemmType<ElementB, LayoutB>;

    // DispatchPolicy
    using DispatchPolicyMmad = Gemm::MmadA8W4Mx<
        ArchTag, enableUnitFlag, false, L1_SCALE_FACTOR_K, L0C_STAGES, L1A_STAGES, L1B_STAGES, L0A_STAGES, L0B_STAGES>;
    using DispatchPolicyPrologue = Gemm::MxA8W4Prologue<ArchTag, L1B_STAGES>;

    // layout (tla)
    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutprologueB = tla::MakeLayout<ElementPrologueB, LayoutPrologueB>(k, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutMxScaleB, true>(mxScaleK, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);
    
    // tile
    using TileCopy = Gemm::Tile::PackedMxA8W4TileCopyTla<
        ArchTag, ElementA, LayoutA, ElementPrologueB, LayoutPrologueB, ElementB, LayoutB, ElementMxScale,
        decltype(layoutMxScaleA), ElementMxScale, decltype(layoutMxScaleB), ElementC, LayoutC, ElementBias, false,
        Gemm::Tile::ScaleGranularity::PER_TENSOR>;

    // BlockMmad - 使用模板参数
    using BlockMmad = Gemm::Block::BlockMmadA8W4Mx<
        DispatchPolicyMmad, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;

    using BlockPrologue =
        Gemm::Block::BlockPrologue<DispatchPolicyPrologue, PrologueSrcType, PrologueDstType, L1TileShape, TileCopy>;

    // Epilogue
    using BlockEpilogue = void;

    // Swizzle offset is 3 and direction is 0.
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    // kernel level
    using MatmulKernel =
        Gemm::Kernel::A8W4GroupedMxMatmul<BlockMmad, BlockPrologue, BlockEpilogue, BlockScheduler, ElementGroupList>;
    
    typename MatmulKernel::Params params{
        problemShape, problemCount, 
        (uint32_t)tId, (uint32_t)tCnt,
        deviceGroupList, deviceA,        
        layoutA, deviceB, layoutprologueB, deviceMxScaleA,
        layoutMxScaleA, deviceMxScaleB, layoutMxScaleB, deviceC, 
        layoutC};

    MatmulKernel gemm_op;
    gemm_op(params);
}

// ============================================================================
// 根据 shape 选择配置的入口函数
// ============================================================================
extern "C" __attribute__((noinline)) __aicore__ 
void tiled_grouped_matmul_w4a8_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args, 
                                uint16_t tId, uint16_t tCnt) {
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    
    // 根据 shape 选择不同的 TileShape 配置
    if (n <= 512 && k >= 2048) {
        // N 小, K 大
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigLargeK>(ios, args, tId, tCnt);
    } else if (n >= 2048 && k <= 512) {
        // N 大, K 小
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigLargeN>(ios, args, tId, tCnt);
    } else {
        // 默认配置
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigBalanced>(ios, args, tId, tCnt);
    }
}

extern "C" __global__ __aicore__ 
void tiled_grouped_matmul_w4a8() { 
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_grouped_matmul_w4a8_impl(null_ptr, nullptr, 0, 0);
}