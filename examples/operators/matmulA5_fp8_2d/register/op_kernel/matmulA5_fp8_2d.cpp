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

#include "matmulA5_fp8_2d_tla.hpp"

using namespace Catlass;
using namespace tla;

struct L1ConfigLargeN4096 {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 1024;
    static constexpr uint32_t L0K = 256;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigLargeN6144 {
    static constexpr uint32_t TN = 256;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

struct L1ConfigBalanced {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<64>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<64>, Int<TN>, Int<L0K>>;
};
template<typename L1Config>
__aicore__ inline void  tiled_matmulA5_fp8_2d_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
    // __gm__ uint8_t*& ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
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
    uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    GemmCoord problemShape{m, n, k};

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    // if no bias, set ElementBias to void
    using ElementBias = void;


    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::ColumnMajor;
    using LayoutTagC = layout::RowMajor;
    LayoutTagA tagA = LayoutTagA::MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::MakeLayout<ElementC>(m, n);


    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    using DispatchPolicy = Gemm::MmadMx<ArchTag, enableUnitFlag, 16>;
    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutTagB, true>(mxScaleK, n);

    using TileCopy = Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementMxScale, decltype(layoutMxScaleA), ElementMxScale,
        decltype(layoutMxScaleB), ElementC, LayoutTagC, void>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    if (m > n) {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
        using MatmulKernel = Gemm::Kernel::MxMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        typename MatmulKernel::Params params{
                problemShape,
                (uint32_t)tId, (uint32_t)tCnt,
                deviceA, layoutA,
                deviceB, layoutB,
                deviceMxScaleA, layoutMxScaleA,
                deviceMxScaleB, layoutMxScaleB,
                deviceC, layoutC};

        MatmulKernel matmulOp;
        matmulOp(params);
    } else {
        using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
        using MatmulKernel = Gemm::Kernel::MxMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
        using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

        typename MatmulKernel::Params params{
                problemShape,
                (uint32_t)tId, (uint32_t)tCnt,
                deviceA, layoutA,
                deviceB, layoutB,
                deviceMxScaleA, layoutMxScaleA,
                deviceMxScaleB, layoutMxScaleB,
                deviceC, layoutC};

        MatmulKernel matmulOp;
        matmulOp(params);
    }
}
extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_fp8_transB_matmul_impl(
    __gm__ uint8_t* ios, 
    __gm__ uint8_t* args, 
    uint16_t tId, 
    uint16_t tCnt
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    
    if (m <= 16) {
        // M <= 16 的情况
        if (n == 4096 && k == 2048) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigLargeN4096>(ios, args, tId, tCnt);
        } else if (n == 6144 && k == 2048) {
            tiled_matmulA5_fp8_2d_impl<L1ConfigLargeN6144>(ios, args, tId, tCnt);
        } else {
            tiled_matmulA5_fp8_2d_impl<L1ConfigBalanced>(ios, args, tId, tCnt);
        }
    } else {
        tiled_matmulA5_fp8_2d_impl<L1ConfigBalanced>(ios, args, tId, tCnt);
    }
}


extern "C" __global__ __aicore__ void tiled_matmulA5_fp8_transB_matmul(){
    __gm__ uint8_t* null_ptr = nullptr;
   tiled_matmulA5_fp8_transB_matmul_impl(null_ptr, nullptr, 0, 0);
}

