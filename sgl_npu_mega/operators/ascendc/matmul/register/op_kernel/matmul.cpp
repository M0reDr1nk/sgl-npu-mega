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

#include "matmul.h"

using namespace Catlass;

using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;

using ArchTag = Arch::AtlasA2;

using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

extern "C" __attribute__((noinline)) __aicore__ unsigned int div(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}

// MegaKernel-compatible tiled_matmul_qkv: reads A,B,C from ios, M,N,K,TM,TN from args
extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_qkv_mk_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);

    unsigned int m = (unsigned int)(args_ptr[0]);
    unsigned int n = (unsigned int)(args_ptr[1]);
    unsigned int k = (unsigned int)(args_ptr[2]);
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    unsigned int numRows = (m + tm - 1) / tm;
    unsigned int numCols = (n + tn - 1) / tn;

    // A tile can run on different physical cores across launches. Keep K
    // traversal fixed so core assignment cannot change FP32 accumulation order.
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync<1, 2, 4, 2, 2, false, false>;
    using L1TileShape = GemmShape<32, 128, 512>;
    using L0TileShape = GemmShape<32, 128, 128>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape,
                                             AType, BType, CType>;
    using BlockEpilogue = void;
    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue,
                                                   BlockScheduler>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    GemmCoord tileShape = {tm, tn, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t *tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) *
                                          sizeof(BlockMmad::ElementA);
    __gm__ uint8_t *tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) *
                                          sizeof(BlockMmad::ElementB);
    __gm__ uint8_t *tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) *
                                          sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile,
                                tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul_qkv_mk(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmul_qkv_mk_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}

// MegaKernel-compatible tiled_matmul_gate: reads A,B,C from ios, M,N,K,TM,TN from args
// L1TileShape 16x16x1024 (same as DEFINE_TILED_MATMUL(gate,...))
extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_gate_mk_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);

    unsigned int m = (unsigned int)(args_ptr[0]);
    unsigned int n = (unsigned int)(args_ptr[1]);
    unsigned int k = (unsigned int)(args_ptr[2]);
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    unsigned int numRows = (m + tm - 1) / tm;
    unsigned int numCols = (n + tn - 1) / tn;

    // Match QKV's core-independent accumulation order.
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync<1, 2, 2, 4, 2, false, false>;
    using L1TileShape = GemmShape<16, 16, 1024>;
    using L0TileShape = GemmShape<16, 16, 256>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape,
                                             AType, BType, CType>;
    using BlockEpilogue = void;
    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue,
                                                   BlockScheduler>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    GemmCoord tileShape = {tm, tn, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t *tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) *
                                          sizeof(BlockMmad::ElementA);
    __gm__ uint8_t *tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) *
                                          sizeof(BlockMmad::ElementB);
    __gm__ uint8_t *tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) *
                                          sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile,
                                tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul_gate_mk(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmul_gate_mk_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);

    unsigned int m = (unsigned int)(args_ptr[0]);
    unsigned int n = (unsigned int)(args_ptr[1]);
    unsigned int k = (unsigned int)(args_ptr[2]);
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    // unsigned int numRows = (m + tm - 1) / tm;
    // unsigned int numCols = (n + tn - 1) / tn;
    unsigned int numRows = div(m, tm);
    unsigned int numCols = div(n, tn);

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<64, 256, 256>;

    using L0TileShape = GemmShape<64, 256, 64>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    GemmCoord tileShape = {tm, tn, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t* tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) * sizeof(BlockMmad::ElementA);
    __gm__ uint8_t* tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) * sizeof(BlockMmad::ElementB);
    __gm__ uint8_t* tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile, tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    pk_runtime::OperatorWait(sysArgs);
    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmul_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_columnmajor_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // ---------------------------------------------------------------------------
    // Bug fix: the original implementation swapped A↔B and M↔N, computing
    // C^T = lmHeadWeight^T * normOutput^T and writing the result in [N,M]
    // row-major layout.  This is correct ONLY when M==1 (BS=1).  For BS>1
    // the output buffer — declared as [M,N] = [numTokens, vocabLocal] row-major
    // — receives transposed data, scrambling per-token logits and producing
    // large divergence from the reference (sglang).
    //
    // Fix: compute C = A * B directly (A = normOutput [M,K] row-major,
    // B = lmHeadWeight [K,N] column-major) and write C in [M,N] row-major,
    // matching the output tensor's declared layout.  The larger L1TileShape
    // (128×256×256) is retained — its N=256 still accommodates the large
    // vocabLocal N dimension, which was the original optimisation goal.
    // ---------------------------------------------------------------------------
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);   // normOutput  [M, K] row-major
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);   // lmHeadWeight [K, N] column-major
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);   // output       [M, N] row-major

    unsigned int m = (unsigned int)(args_ptr[0]);  // numTokens
    unsigned int n = (unsigned int)(args_ptr[1]);  // vocabLocal
    unsigned int k = (unsigned int)(args_ptr[2]);  // hiddenSize
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    unsigned int numRows = (m + tm - 1) / tm;
    unsigned int numCols = (n + tn - 1) / tn;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<128, 256, 256>;

    using L0TileShape = GemmShape<128, 256, 64>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    GemmCoord tileShape = {tm, tn, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t* tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) * sizeof(BlockMmad::ElementA);
    __gm__ uint8_t* tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) * sizeof(BlockMmad::ElementB);
    __gm__ uint8_t* tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile, tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul_columnmajor(){
    __gm__ uint8_t* null_ptr = nullptr;
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        tiled_matmul_columnmajor_impl_v2((__gm__ const uint64_t *)null_ptr, &invocation.system);
    }
}
