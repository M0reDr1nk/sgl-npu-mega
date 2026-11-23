/*
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef CATLASS_GEMM_KERNEL_GROUPED_MATMUL_NSPLIT_HPP
#define CATLASS_GEMM_KERNEL_GROUPED_MATMUL_NSPLIT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Gemm::Kernel {

// N-only split variant of GroupedMatmulSliceM.
//
// Each tile covers ALL experts but only one N-slice.
// Tile count = ceil(N / TN) instead of numExperts * ceil(N / TN).
// The kernel loops over all experts internally, skipping those with currentM==0.
//
// All A/C data is stored in 2D flat layout indexed by groupList (cumsum format).
// Each expert's rows are packed contiguously — expert e starts at groupList[e-1] (or 0).
// B is 3D [numExperts, K, N] in NZ layout, one contiguous block per expert.
//
// Params fields:
//   problemShape  — {M_total, N, K} where M_total is the sum of all experts' rows.
//                    M_total is not directly used for compute; actual M comes from groupList.
//   numGroups     — total expert count.
//   tileNId       — which N-slice this tile handles.
//   tileNNum      — total number of N-slices.
//   tileN         — N-slice size (TN).
//   ldn           — full N for NZ layout stride and C row stride.
template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    class ElementGroupList_
>
class GroupedMatmulSliceN {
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
        GemmCoord problemShape;   // {M_total, N, K} — M_total unused for per-expert compute
        uint32_t numGroups;       // expert count
        uint32_t tileNId;         // which N-slice
        uint32_t tileNNum;        // total N-slices
        uint32_t tileN;           // TN (N-slice size)
        uint32_t ldn;             // full N for NZ layout stride and C row stride
        __gm__ ElementGroupList *ptrGroupList;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;          // unused directly; per-expert layoutA created in loop
        __gm__ ElementB *ptrB;
        LayoutB layoutB;          // full {K, ldn} NZ layout for single expert's B
        __gm__ ElementC *ptrC;
        LayoutC layoutC;          // unused directly; per-expert layoutC created in loop

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_, uint32_t numGroups_,
            uint32_t tileNId_, uint32_t tileNNum_, uint32_t tileN_, uint32_t ldn_,
            GM_ADDR ptrGroupList_,
            GM_ADDR ptrA_, LayoutA const &layoutA_,
            GM_ADDR ptrB_, LayoutB const &layoutB_,
            GM_ADDR ptrC_, LayoutC const &layoutC_
        ) : problemShape(problemShape_),
            numGroups(numGroups_), tileNId(tileNId_), tileNNum(tileNNum_), tileN(tileN_), ldn(ldn_),
            ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrC(reinterpret_cast<__gm__ ElementC *>(ptrC_)), layoutC(layoutC_)
        {
        }
    };

    struct Arguments {
        GemmCoord problemShape;
        uint32_t numGroups;
        uint32_t tileNId;
        uint32_t tileNNum;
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
        uint32_t K = args.problemShape.k();
        uint32_t M = args.problemShape.m();
        // LayoutB is the full {K, ldn} NZ layout for a single expert's B matrix.
        LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(K, args.ldn);
        // LayoutA/LayoutC: pass valid but placeholder values.
        // These are not used in the AIC operator — per-expert layouts are
        // constructed dynamically inside the expert loop.
        LayoutA layoutA{M, K};
        LayoutC layoutC{M, args.ldn};
        Params params{args.problemShape, args.numGroups,
            args.tileNId, args.tileNNum, args.tileN, args.ldn,
            args.ptrGroupList,
            args.ptrA, layoutA,
            args.ptrB, layoutB,
            args.ptrC, layoutC};
        return params;
    }

    // Methods
    CATLASS_HOST_DEVICE
    GroupedMatmulSliceN() {}

    CATLASS_HOST_DEVICE
    ~GroupedMatmulSliceN() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        // Global buffer handles for A, C, groupList — shared across all experts.
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);

        uint32_t numGroups = params.numGroups;
        uint32_t tileNId   = params.tileNId;
        uint32_t tileNNum  = params.tileNNum;
        uint32_t tileN     = params.tileN;
        uint32_t K = params.problemShape.k();
        uint32_t N = params.problemShape.n();

        // Actual N size for this N-slice (last slice may be smaller).
        uint32_t actualNShape = (tileNId == tileNNum - 1)
            ? N - (tileNNum - 1) * tileN : tileN;

        // Pre-compute NZ layout constants shared across all experts.
        LayoutB layoutB = params.layoutB;
        // NZ capacity of a single expert's B matrix: offset to row K (one past last row).
        int64_t singleGroupNZCapacity = layoutB.GetOffset(MatrixCoord{K, 0});
        // Within-group column offset for this N-slice (NZ-aware).
        int64_t withinGroupColOffset = layoutB.GetOffset(MatrixCoord{0, tileNId * tileN});

        // Loop over all experts — skip those with currentM == 0.
        // A's flat offset advances by currentM*K per expert.
        int64_t gmGroupOffsetA = 0;
        for (uint32_t e = 0; e < numGroups; ++e) {
            int32_t groupStart = (e == 0) ? 0 : groupList.GetValue(e - 1);
            int32_t groupEnd   = groupList.GetValue(e);
            uint32_t currentM  = static_cast<uint32_t>(groupEnd - groupStart);
            if (currentM == 0) {
                continue;
            }

            // Per-expert problem shape.
            GemmCoord actualProblemShape{currentM, actualNShape, K};

            // Per-expert layouts.
            LayoutA layoutA = LayoutA{currentM, K}.GetTileLayout(actualProblemShape.GetCoordMK());
            LayoutC layoutC = LayoutC{currentM, params.ldn}.GetTileLayout(
                GemmCoord{currentM, actualNShape, 1}.GetCoordMN());

            // Per-expert B/C offsets.
            int64_t gmGroupOffsetB = e * singleGroupNZCapacity + withinGroupColOffset;
            // C output: 2D flat layout indexed by groupList.
            // Expert e's output starts at groupStart * ldn, plus the N-slice offset.
            int64_t gmGroupOffsetC = static_cast<int64_t>(groupStart) * params.ldn + tileNId * tileN;

            // Initialize block scheduler and matmul unit for this expert.
            Arch::Resource<ArchTag> resource;
            BlockMmad blockMmad(resource);
            BlockScheduler blockScheduler;
            blockScheduler.Update(actualProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            AscendC::GlobalTensor<ElementB> gmB;
            gmB.SetGlobalBuffer(params.ptrB + gmGroupOffsetB);
            if (CeilDiv(currentM, L1TileShape::M) == 1) {
                gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }

            // L1 block loop for this expert.
            int64_t gmOffsetAPreload{0};
            for (uint32_t loopIdx = 0; loopIdx < coreLoops; ++loopIdx) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                // L1 cache reuse: if this A block was already loaded, skip reload.
                bool isFirstBlock = (loopIdx == 0);
                bool needLoadL1 = true;
                if (isFirstBlock) {
                    gmOffsetAPreload = gmOffsetA;
                } else if (gmOffsetA == gmOffsetAPreload) {
                    needLoadL1 = false;
                } else {
                    gmOffsetAPreload = gmOffsetA;
                }

                blockMmad(
                    gmA[gmGroupOffsetA + gmOffsetA], layoutA,
                    gmB[gmOffsetB], layoutB,
                    gmC[gmGroupOffsetC + gmOffsetC], layoutC,
                    actualBlockShape, needLoadL1);
            }

            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                blockMmad.SynchronizeBlock();
            }

            AscendC::PipeBarrier<PIPE_ALL>();

            // Advance A offset to next expert's rows in the flat buffer.
            gmGroupOffsetA += static_cast<int64_t>(currentM) * K;
        }
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params)
    {
    }
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_GROUPED_MATMUL_NSPLIT_HPP
