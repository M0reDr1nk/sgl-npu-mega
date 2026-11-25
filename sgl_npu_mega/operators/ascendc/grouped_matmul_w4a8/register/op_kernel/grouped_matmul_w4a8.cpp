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

#include "weight_quant_a8w4_grouped_mx_matmul.hpp"
#include "../../../swiglu_group_quant/register/op_kernel/swiglu_mx_quant_perf.h"
#include "grouped_matmul_fused.hpp"

using namespace Catlass;
using namespace tla;

namespace {
constexpr uint8_t FUSED_STAGE_SYNC_MODE = 4;
constexpr uint16_t FUSED_GATEUP_READY_FLAG = 12;
constexpr uint16_t FUSED_SECOND_AIV_FLAG_OFFSET = 16;
constexpr uint64_t MATMUL_TILING_FIELD_COUNT = 5;
}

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

// Routed MoE inference has a small total M and an even smaller per-expert M.
// Avoid provisioning/copying the 128-row Balanced tile for these experts.
// This matches the proven small-M shape used by the standalone A8W4 matmul.
struct W4A8GroupedConfigSmallM {
    using L1TileShape = Shape<Int<16>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<16>, Int<256>, Int<128>>;
};

// ============================================================================
// 模板化的 Grouped Matmul 实现
// ============================================================================
template <typename L1Config>
__aicore__ inline void tiled_grouped_matmul_w4a8_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, 
    uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs, bool splitN = false) {
    
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios; 
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]); 
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]); 
    __gm__ uint8_t *deviceGroupList = (__gm__ uint8_t*)(ios_ptr[2]); 
    __gm__ uint8_t *deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[3]); 
    __gm__ uint8_t *deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[4]); 
    __gm__ uint8_t *deviceActiveExperts = (__gm__ uint8_t*)(ios_ptr[5]);
    // ios_ptr[6] is the graph-only expert dependency.
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[7]);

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
    
    const uint32_t expertTileCount = static_cast<uint32_t>(args_ptr[4]);
    typename MatmulKernel::Params params{
        problemShape, problemCount, 
        (uint32_t)tId, (uint32_t)tCnt, expertTileCount, splitN,
        deviceGroupList, deviceActiveExperts, deviceA,
        layoutA, deviceB, layoutprologueB, deviceMxScaleA,
        layoutMxScaleA, deviceMxScaleB, layoutMxScaleB, deviceC, 
        layoutC};

    // Keep one kernel object alive across all experts assigned to this lane so
    // AIC/AIV resources and double-buffer synchronization are initialized and
    // drained only once.
    MatmulKernel gemm_op;
    pk_runtime::OperatorWait(sysArgs);
    gemm_op(params);
}

// ============================================================================
// 根据 shape 选择配置的入口函数
// ============================================================================
__aicore__ inline
void DispatchGroupedMatmul(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs,
                                bool splitN = false) {
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    
    // 根据 shape 选择不同的 TileShape 配置
    if (m <= 64) {
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigSmallM>(ios, args, tId, tCnt, sysArgs, splitN);
    } else if (n <= 512 && k >= 2048) {
        // N 小, K 大
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigLargeK>(ios, args, tId, tCnt, sysArgs, splitN);
    } else if (n >= 2048 && k <= 512) {
        // N 大, K 小
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigLargeN>(ios, args, tId, tCnt, sysArgs, splitN);
    } else {
        // 默认配置
        tiled_grouped_matmul_w4a8_impl<W4A8GroupedConfigBalanced>(ios, args, tId, tCnt, sysArgs, splitN);
    }
}

// MK calls exported entries through the common two-pointer child ABI.
extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    DispatchGroupedMatmul(ios, args, tId, tCnt, sysArgs, false);
}

__aicore__ inline SwigluGroupQuantTilingData LoadSwigluTiling(
    __gm__ uint8_t *args)
{
    __gm__ SwigluGroupQuantTilingData *params =
        reinterpret_cast<__gm__ SwigluGroupQuantTilingData *>(
            args + MATMUL_TILING_FIELD_COUNT * sizeof(uint64_t));
    SwigluGroupQuantTilingData tiling;
    tiling.bs = params->bs;
    tiling.d = params->d;
    tiling.splitD = params->splitD;
    tiling.scaleCol = params->scaleCol;
    tiling.rowOfFormerBlock = params->rowOfFormerBlock;
    tiling.rowOfTailBlock = params->rowOfTailBlock;
    tiling.rowLoopOfFormerBlock = params->rowLoopOfFormerBlock;
    tiling.rowLoopOfTailBlock = params->rowLoopOfTailBlock;
    tiling.rowFactor = params->rowFactor;
    tiling.tailRowFactorOfFormerBlock = params->tailRowFactorOfFormerBlock;
    tiling.tailRowFactorOfTailBlock = params->tailRowFactorOfTailBlock;
    tiling.dLoop = params->dLoop;
    tiling.dFactor = params->dFactor;
    tiling.tailDFactor = params->tailDFactor;
    tiling.roundScale = params->roundScale;
    tiling.outputOrigin = params->outputOrigin;
    tiling.clampLimit = params->clampLimit;
    tiling.hasClampLimit = params->hasClampLimit;
    tiling.g = params->g;
    tiling.ubSize = params->ubSize;
    tiling.gLoop = params->gLoop;
    tiling.gFactor = params->gFactor;
    tiling.tailGFactor = params->tailGFactor;
    tiling.coreNum = params->coreNum;
    tiling.expertTileCount = params->expertTileCount;
    return tiling;
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_swiglu_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // Stage 1 uses the existing, proven A8W4 mixed kernel and writes its BF16
    // gate/up result to the first output. Keeping this buffer inside one graph
    // node removes the separate SwiGLU tile dispatch while preserving accuracy.
    tiled_grouped_matmul_w4a8_impl_v2(packedArgs, sysArgs);

    // The AIC has drained all pending MMAD stores before reaching this point.
    // Notify both AIV sub-cores; only sub-core 0 performs the vector stage so
    // the fused node uses the same 32-way expert-lane mapping as the stable path.
    if ASCEND_IS_AIC {
        AscendC::CrossCoreSetFlag<FUSED_STAGE_SYNC_MODE, PIPE_FIX>(
            FUSED_GATEUP_READY_FLAG);
        AscendC::CrossCoreSetFlag<FUSED_STAGE_SYNC_MODE, PIPE_FIX>(
            FUSED_GATEUP_READY_FLAG + FUSED_SECOND_AIV_FLAG_OFFSET);
        return;
    }
    if ASCEND_IS_AIV {
        AscendC::CrossCoreWaitFlag<FUSED_STAGE_SYNC_MODE, PIPE_V>(
            FUSED_GATEUP_READY_FLAG);
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }

        __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
        GM_ADDR groupList = reinterpret_cast<GM_ADDR>(io[2]);
        GM_ADDR gateUp = reinterpret_cast<GM_ADDR>(io[7]);
        GM_ADDR y = reinterpret_cast<GM_ADDR>(io[8]);
        GM_ADDR yScale = reinterpret_cast<GM_ADDR>(io[9]);
        GM_ADDR yOrigin = reinterpret_cast<GM_ADDR>(io[10]);
        SwigluGroupQuantTilingData tiling = LoadSwigluTiling(args);

        AscendC::TPipe pipe;
        SwigluGroupQuant::SwigluMxQuantPerf<
            bfloat16_t, FP8E4M3, FP8E8M0, true> op;
        op.Init(
            gateUp, nullptr, groupList, y, yScale, yOrigin,
            &tiling, &pipe, tId, tCnt);
        op.Process(tId, tCnt);
    }
}

extern "C" __global__ __aicore__ 
void tiled_grouped_matmul_w4a8() { 
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_grouped_matmul_w4a8_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}

extern "C" __global__ __aicore__
void tiled_grouped_matmul_w4a8_down() {

    DispatchGroupedMatmul(nullptr, nullptr, 0, 0, nullptr, true);
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_down_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    DispatchGroupedMatmul(ios, args, tId, tCnt, sysArgs, true);
}

extern "C" __global__ __aicore__
void tiled_grouped_matmul_w4a8_swiglu()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_grouped_matmul_w4a8_swiglu_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_swiglu_ub_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tile = sysArgs->blockIdx;
    const uint16_t tiles = sysArgs->blockDim;

    pk_runtime::OperatorWait(sysArgs);
    const uint32_t tileN = reinterpret_cast<__gm__ GroupedMatmulFusedArgs *>(args)->tileN;
    if (tileN == 128) {
        MkGroupedFusion::Kernel<true, 128> op(ios, args, tile, tiles);
        op.Run();
    } else {
        MkGroupedFusion::Kernel<true, 256> op(ios, args, tile, tiles);
        op.Run();
    }
}

extern "C" __global__ __aicore__ void tiled_grouped_matmul_w4a8_swiglu_ub() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_grouped_matmul_w4a8_swiglu_ub_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_finalize_ub_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tile = sysArgs->blockIdx;
    const uint16_t tiles = sysArgs->blockDim;

    pk_runtime::OperatorWait(sysArgs);
    const uint32_t tileN = reinterpret_cast<__gm__ GroupedMatmulFusedArgs *>(args)->tileN;
    if (tileN == 128) {
        MkGroupedFusion::Kernel<false, 128> op(ios, args, tile, tiles);
        op.Run();
    } else if (tileN == 512) {
        MkGroupedFusion::Kernel<false, 512> op(ios, args, tile, tiles);
        op.Run();
    } else {
        MkGroupedFusion::Kernel<false, 256> op(ios, args, tile, tiles);
        op.Run();
    }
}

extern "C" __global__ __aicore__ void tiled_grouped_matmul_w4a8_finalize_ub() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_grouped_matmul_w4a8_finalize_ub_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
