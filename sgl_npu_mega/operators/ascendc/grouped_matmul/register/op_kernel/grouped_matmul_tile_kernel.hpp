/*
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_HPP
#define CATLASS_GEMM_KERNEL_GROUPED_MATMUL_M_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg{Catlass::L2_OFFSET};

namespace Catlass::Gemm::Kernel {

// Template for grouped matmul kernel. Compute grouped C = A * B
// All A/C data is stored in 2D flat layout indexed by groupList (cumsum format).
// Each expert's rows are packed contiguously — expert e starts at groupList[e-1] (or 0).
// The 3D schema shape [numExperts, M, N] controls tile count and buffer allocation,
// but the kernel reads/writes data using 2D flat offsets.
template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    class ElementGroupList_
>
class GroupedMatmulSliceM {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using ElementGroupList = ElementGroupList_;

    using BlockScheduler = BlockScheduler_;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t problemId;
        uint32_t tileN;
        uint32_t ldn;  // leading dimension of N for output C (full output N).
                       // LayoutC uses ldn as row stride so that each N-tile
                       // writes output at the correct offset in the full tensor.
        __gm__ ElementGroupList *ptrGroupList;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        __gm__ ElementB *ptrB;
        LayoutB layoutB;
        __gm__ ElementC *ptrC;
        LayoutC layoutC;

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_, uint32_t problemCount_, uint32_t problemId_,
            uint32_t tileN_, uint32_t ldn_,
            GM_ADDR ptrGroupList_,
            GM_ADDR ptrA_, LayoutA const &layoutA_,
            GM_ADDR ptrB_, LayoutB const &layoutB_,
            GM_ADDR ptrC_, LayoutC const &layoutC_
        ) : problemShape(problemShape_),
            problemCount(problemCount_), problemId(problemId_), tileN(tileN_), ldn(ldn_),
            ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrC(reinterpret_cast<__gm__ ElementC *>(ptrC_)), layoutC(layoutC_)
        {
        }
    };
    struct Arguments{
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t problemId;
        uint32_t tileN;
        uint32_t ldn;
        uint8_t *ptrGroupList;
        uint8_t *ptrA;
        uint8_t *ptrB;
        uint8_t *ptrC;
    };
    static bool CanImplement(const Arguments &args)
    {
        return true;
    }
    static size_t GetWorkspaceSize(const Arguments &args)
    {
        return 0;
    }
    static Params ToUnderlyingArguments(const Arguments &args, void* workspace)
    {
        uint32_t m = args.problemShape.m();
        uint32_t n = args.problemShape.n();
        uint32_t k = args.problemShape.k();
        LayoutA layoutA{m, k};
        // Use ldn (full N) for NZ layout stride calculation, like BLAS ldb
        LayoutB layoutB{k, args.ldn};
        // LayoutC uses ldn as the row stride so that each N-tile writes at
        // the correct offset in the full output tensor.
        LayoutC layoutC{m, args.ldn};
        Params params{args.problemShape, args.problemCount, args.problemId,
            args.tileN, args.ldn,
            args.ptrGroupList,
            args.ptrA, layoutA,
            args.ptrB, layoutB,
            args.ptrC, layoutC};
        return params;
    }
    // Methods
    CATLASS_HOST_DEVICE
    GroupedMatmulSliceM() {}
    // Methods
    CATLASS_HOST_DEVICE
    ~GroupedMatmulSliceM(){}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        BlockScheduler blockScheduler;
        Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t problemId = params.problemId;
        uint32_t tileNNum = CeilDiv(params.problemShape.n(), params.tileN); // N-dimension tile count
        uint32_t tileN = params.tileN;
        
        // Row direction: partitioned by expert (groupIdx)
        uint32_t groupIdx = problemId / tileNNum;
        uint32_t tileNId  = problemId % tileNNum;
        uint32_t currentM = (groupIdx == 0) ? groupList.GetValue(groupIdx) :
            (groupList.GetValue(groupIdx) - groupList.GetValue(groupIdx - 1));
        if (currentM == 0) {
            return;
        }

        uint32_t actualNShape = (tileNId == tileNNum - 1) ? params.problemShape.n() - (tileNNum - 1) * tileN : tileN;
        GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        GemmCoord actualProblemShape{currentM, actualNShape, params.problemShape.k()};
        
        // A (X) is 2D flat buffer indexed by groupList (cumsum format).
        // A is a flat buffer where each expert's rows are packed contiguously.
        // This matches init_routing's 2D flat output layout.
        //
        // B (W) is [numExperts, N, K] in NZ layout.
        // gmGroupOffsetB is computed using layoutB.GetOffset for NZ-aware addressing.
        // The simple linear formula (groupIdx * ldn * K) only works when K and ldn
        // are multiples of the NZ fractal alignment (2 and 16 for bf16 respectively).
        // Using layoutB.GetOffset correctly handles NZ fractal block structure for
        // both the per-group offset and the within-group column offset.
        //
        // C (Y) uses 2D flat layout indexed by groupList: expert e's output starts at groupList[e-1]*N.
        // This matches the kernel's 2D flat addressing, ensuring swiglu reads correctly.
        // The schema 3D shape [numExperts, M, N] only affects buffer allocation size, not actual layout.
        if (groupIdx == 0) {
            gmGroupOffsetA = 0;
            gmGroupOffsetC = tileNId * tileN;
        }
        else {
            gmGroupOffsetA = groupList.GetValue(groupIdx - 1) * inGroupProblemShape.k();
            // C output: 2D flat layout indexed by groupList (same as A).
            // expert e starts at groupList[e-1] * N, matching swiglu's 2D flat input expectation.
            gmGroupOffsetC = groupList.GetValue(groupIdx - 1) * inGroupProblemShape.n() + tileNId * tileN;
        }

        LayoutA layoutA = params.layoutA.GetTileLayout(actualProblemShape.GetCoordMK());
        // LayoutB must use the full {K, N} dimensions so that nZ layout's physical
        // addressing (fractal/C0 block structure) is correct for the full B matrix.
        // The N-tile offset is handled by gmGroupOffsetB (computed via layoutB.GetOffset
        // below), and the logical compute shape is limited to actualNShape columns
        // by the blockScheduler and actualBlockShape.
        LayoutB layoutB = params.layoutB;

        // Recompute gmGroupOffsetB using layoutB.GetOffset for correct nZ addressing.
        // The original simple linear formula (col * K) only works for column-major,
        // not for nZ format where columns are grouped into fractals of 16.
        // Note: tileN must be a multiple of 16 (nZ fractal alignment) for correct
        // sub-matrix addressing when TN < N.
        {
            // Compute the within-group column offset using nZ-aware GetOffset.
            // layoutB is constructed for {K, N_full}, so GetOffset({0, col}) gives
            // the correct physical offset to column `col` in nZ format.
            int64_t withinGroupColOffset = layoutB.GetOffset(
                MatrixCoord{0, tileNId * tileN});
            // Compute the per-group B offset in nZ format.
            // Each expert's B occupies nzCapacity(ElementB, K, N) elements.
            // In nZ layout, the offset to row K (one past the last row) equals the
            // total nZ capacity for one group's B matrix. This works because nZ
            // stores data in row-fractal-major order, so GetOffset({K, 0}) gives
            // the first element past the entire matrix, which is the total capacity.
            // NOTE: GetOffset({0, N}) does NOT give the capacity — it gives the
            // offset to column N within the first row fractal, which is much smaller
            // and incorrect when N is not a multiple of the nZ fractal width (16).
            int64_t singleGroupNZCapacity = layoutB.GetOffset(
                MatrixCoord{params.problemShape.k(), 0});
            gmGroupOffsetB = groupIdx * singleGroupNZCapacity + withinGroupColOffset;
        }

        // LayoutC uses ldn as the row stride (second dimension).
        // This ensures that row offsets in C are computed with the full N stride,
        // while the actual compute shape uses actualNShape (the tile's N).
        // When ldn == N (no N-tiling), this degenerates to the original behavior.
        LayoutC layoutC = LayoutC{currentM, params.ldn}.GetTileLayout(
            GemmCoord{currentM, actualNShape, 1}.GetCoordMN());

        blockScheduler.Update(actualProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(params.ptrB + gmGroupOffsetB);
        if (CeilDiv(currentM, L1TileShape::M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        // Determine the starting loopIdx of the current core under the current groupIdx
        // Loop through the matmul of each groupIdx
        int64_t gmOffsetAPreload{0};
        for (uint32_t loopIdx = 0; loopIdx < coreLoops; loopIdx += 1) {
            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            // B's gmGroupOffsetB already includes the within-group column offset
            // (via layoutB.GetOffset({0, tileNId*tileN})), so offsetB only needs
            // the block-local column coordinate (blockCoord.n() * L1TileShape::N).
            MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);

            // Judge whether the current blockA is already on L1Cache
            bool isFirstBlock = (loopIdx == 0);
            bool needLoadL1 = true;
            if (isFirstBlock) {
                gmOffsetAPreload = gmOffsetA;
            } else {
                if (gmOffsetA == gmOffsetAPreload) {
                    needLoadL1 = false;
                } else {
                    gmOffsetAPreload = gmOffsetA;
                }
            }

            // Compute block-scoped matrix multiply-add
            blockMmad(
                gmA[gmGroupOffsetA + gmOffsetA], layoutA,
                gmB[gmOffsetB], layoutB,
                gmC[gmGroupOffsetC + gmOffsetC], layoutC,
                actualBlockShape, needLoadL1
            );
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params)
    {
    }
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_GROUPED_MATMUL_HPP
