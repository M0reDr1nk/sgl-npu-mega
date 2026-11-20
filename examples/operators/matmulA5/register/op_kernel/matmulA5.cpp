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

#include "matmulA5.h"

using namespace Catlass;
using namespace tla;


template<typename LayoutTagB>
struct L1ConfigLargeK {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 3072;
    static constexpr uint32_t L0K = 512;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigMediumN {
    static constexpr uint32_t TN = 16;
    static constexpr uint32_t TK = 128;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigLargeN6144 {
    static constexpr uint32_t TN = 192;
    static constexpr uint32_t TK = 512;
    static constexpr uint32_t L0K = 64;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigLargeN19360 {
    static constexpr uint32_t TN = 304;
    static constexpr uint32_t TK = 384;
    static constexpr uint32_t L0K = 48;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigSmallM {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 128;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<16>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<16>, Int<TN>, Int<L0K>>;
};

template<typename LayoutTagB>
struct L1ConfigBalanced {
    static constexpr uint32_t TN = 128;
    static constexpr uint32_t TK = 256;
    static constexpr uint32_t L0K = 128;
    using L1TileShape = Shape<Int<64>, Int<TN>, Int<TK>>;
    using L0TileShape = Shape<Int<64>, Int<TN>, Int<L0K>>;
};


template<typename LayoutTagB, typename L1Config, class ElementA, class ElementB, class ElementC>
__aicore__ inline void tiled_matmul_impl(
    __gm__ uint8_t* ios, 
    __gm__ uint8_t* args, 
    uint16_t tId, 
    uint16_t tCnt
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[2]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);

    GemmCoord problemShape{m, n, k};

    using ElementBias = void;
    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    
    LayoutTagA tagA = LayoutTagA::template MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::template MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::template MakeLayout<ElementC>(m, n);

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident, 
        l1AStages, l1BStages, l0AStages, l0BStages>;

    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC, ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Params params{
        problemShape, 
        (uint32_t)tId, (uint32_t)tCnt, 
        deviceA, layoutA, 
        deviceB, layoutB, 
        deviceC, layoutC
    };

    MatmulKernel matmulOp;
    matmulOp(params);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_impl(
    __gm__ uint8_t* ios, 
    __gm__ uint8_t* args, 
    uint16_t tId, 
    uint16_t tCnt
){
    tiled_matmul_impl<layout::RowMajor, L1ConfigBalanced<layout::RowMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
}

extern "C" __global__ __aicore__ void tiled_matmulA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmulA5_impl(null_ptr, nullptr, 0, 0);
}


//入口函数

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_columnmajorA5_impl(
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
        if (n <= 512 && k >= 2048) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeK<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
        } else if (n <= 512 && k <= 512) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigMediumN<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
        } else if (n == 6144 && k == 6144){
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeN6144<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
        }else if (n == 19360 && k == 6144){
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeN19360<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
        }else {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigSmallM<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
        }
    } else {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigBalanced<layout::ColumnMajor>, bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
    }
}

extern "C" __global__ __aicore__ void tiled_matmul_columnmajorA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmul_columnmajorA5_impl(null_ptr, nullptr, 0, 0);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_f32_bf16_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    
    if (m <= 16) {
        // M <= 16 的情况
        if (n <= 512 && k >= 2048) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeK<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
        } else if (n <= 512 && k <= 512) {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigMediumN<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
        } else if (n == 6144 && k == 6144){
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeN6144<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
        }else if (n == 19360 && k == 6144){
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigLargeN19360<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
        }else {
            tiled_matmul_impl<layout::ColumnMajor, L1ConfigSmallM<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
        }
    } else {
        tiled_matmul_impl<layout::ColumnMajor, L1ConfigBalanced<layout::ColumnMajor>, bfloat16_t, bfloat16_t, float>(ios, args, tId, tCnt);
    }
}
 
extern "C" __global__ __aicore__ void tiled_matmulA5_f32_bf16(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmulA5_f32_bf16_impl(null_ptr, nullptr, 0, 0);
}