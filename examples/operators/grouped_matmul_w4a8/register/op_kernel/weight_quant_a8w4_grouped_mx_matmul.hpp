/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// Template for MxMatmul kernel. Compute C = (MxScaleA x A) * (MxScaleB x B) + Bias
template <class BlockMmad_, class BlockPrologue_, class BlockEpilogue_, class BlockScheduler_, class ElementGroupList_>
class A8W4GroupedMxMatmul {
public:
    using BlockMmad = BlockMmad_;
    using BlockPrologue = BlockPrologue_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementPrologueB = typename BlockMmad::TileCopy::ElementPrologueB;
    using LayoutPrologueB = typename BlockMmad::TileCopy::LayoutPrologueB;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using LayoutTagL1B = typename BlockMmad::LayoutTagL1B;

    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = ElementGroupList_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    // L1B STAGES
    static constexpr uint32_t L1B_STAGES = 2;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t tileId; // tile 代替核心分配任务
        uint32_t tileN;// 总共多少 tile
        uint32_t expertTileCount;
        bool splitN;
        GM_ADDR ptrGroupList;
        GM_ADDR ptrActiveExperts;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutPrologueB layoutPrologueB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrBias;

        // Methods
        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, uint32_t problemCount_, 
            uint32_t tileId_, uint32_t tileN_, uint32_t expertTileCount_, bool splitN_,
            GM_ADDR ptrGroupList_, GM_ADDR ptrActiveExperts_, GM_ADDR ptrA_,
            LayoutA layoutA_, GM_ADDR ptrB_, LayoutPrologueB layoutPrologueB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA layoutMxScaleA_, GM_ADDR ptrMxScaleB_, LayoutMxScaleB layoutMxScaleB_, GM_ADDR ptrC_,
            LayoutC layoutC_, GM_ADDR ptrBias_ = nullptr)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              tileId(tileId_), tileN(tileN_), expertTileCount(expertTileCount_), splitN(splitN_),
              ptrGroupList(ptrGroupList_),
              ptrActiveExperts(ptrActiveExperts_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrB(ptrB_),
              layoutPrologueB(layoutPrologueB_),
              ptrMxScaleA(ptrMxScaleA_),
              layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_),
              layoutMxScaleB(layoutMxScaleB_),
              ptrC(ptrC_),
              layoutC(layoutC_),
              ptrBias(ptrBias_)
        {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t tileId;
        uint32_t tileN;
        uint32_t expertTileCount{1};
        bool splitN{false};
        uint8_t* ptrGroupList;
        uint8_t* ptrActiveExperts;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutPrologueB layoutPrologueB;
        uint8_t* ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        uint8_t* ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        uint8_t* ptrC;
        LayoutC layoutC;
        uint8_t* ptrBias{nullptr};
    };

    static bool CanImplement(const Arguments& args)
    {
        return AscendC::Std::is_one_of_v<ElementA, float8_e4m3_t, float8_e5m2_t, float4_e2m1x2_t, float4_e1m2x2_t> &&
               AscendC::Std::is_one_of_v<ElementB, float8_e4m3_t, float8_e5m2_t, float4_e2m1x2_t, float4_e1m2x2_t> &&
               std::is_same_v<ElementMxScaleA, float8_e8m0_t> && std::is_same_v<ElementMxScaleB, float8_e8m0_t>;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        Params params{args.problemShape,   args.problemCount, args.tileId,      args.tileN, args.expertTileCount, args.splitN,
                      args.ptrGroupList,   args.ptrActiveExperts, args.ptrA,
                      args.layoutA,        args.ptrB,         args.layoutPrologueB, args.ptrMxScaleA,
                      args.layoutMxScaleA, args.ptrMxScaleB,  args.layoutMxScaleB,  args.ptrC,
                      args.layoutC,        args.ptrBias};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    A8W4GroupedMxMatmul()
    {
        if constexpr (tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
        if ASCEND_IS_AIC {
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + i);
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX + i);
            }
        }
    }

    // Destructor
    CATLASS_DEVICE
    ~A8W4GroupedMxMatmul()
    {
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + i);
            }
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <class TensorC>
    CATLASS_DEVICE uint32_t RunAicBlocks(
        Params const& params, BlockMmad& blockMmad, TensorC const& tensorC,
        AscendC::GlobalTensor<ElementGroupList>& groupList, uint32_t groupIdx,
        uint32_t nSlice, uint32_t nSlices)
    {
        if (groupIdx >= params.problemCount) return 0;
        const uint32_t currentCumsum = groupList.GetValue(groupIdx);
        const uint32_t prevCumsum = (groupIdx == 0) ? 0 : groupList.GetValue(groupIdx - 1);
        const uint32_t currentM = currentCumsum - prevCumsum;
        if (currentM == 0) return 0;

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        const int64_t totalM = static_cast<int64_t>(prevCumsum);
        const int64_t mxScaleAlignedK =
            static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(params.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);
        const int64_t gmGroupOffsetMxScaleA = static_cast<int64_t>(prevCumsum) * mxScaleAlignedK;
        const int64_t gmGroupOffsetMxScaleB =
            static_cast<int64_t>(groupIdx) * mxScaleAlignedK * params.problemShape.n();

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        const auto tileM = GetTileM(currentM);
        auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScaleA, layout::RowMajor, false>(
            inGroupProblemShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(inGroupProblemShape.k()));
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB + gmGroupOffsetMxScaleB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA + gmGroupOffsetMxScaleA);
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<GlobalTensorBiasType> gmBias;
        auto tensorBias = tla::MakeTensor(gmBias, tla::MakeLayout(params.problemShape.n()), Arch::PositionGM{});

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            // Each N tile has exactly one owner. K accumulation within the
            // tile is unchanged, so this schedule preserves BF16 results.
            if (blockCoord.n() % nSlices != nSlice) continue;
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(totalM + blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(totalM + blockCoord.m() * tileM, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));
            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                auto tensorBlockBias = GetTile(
                    tensorBias, tla::MakeCoord(blockCoord.n() * L1_TILE_N), tla::MakeShape(actualBlockShape.n()));
                blockMmad(
                    tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB,
                    tensorBlockBias);
            }
        }
        return blockCount;
    }

    CATLASS_DEVICE uint32_t RunAivBlocks(
        Params const& params, BlockPrologue& blockPrologue,
        typename BlockPrologue::Params const& prologueParams,
        AscendC::GlobalTensor<ElementGroupList>& groupList, uint32_t groupIdx,
        uint32_t nSlice, uint32_t nSlices)
    {
        if (groupIdx >= params.problemCount) return 0;
        const uint32_t currentCumsum = groupList.GetValue(groupIdx);
        const uint32_t prevCumsum = (groupIdx == 0) ? 0 : groupList.GetValue(groupIdx - 1);
        const uint32_t currentM = currentCumsum - prevCumsum;
        if (currentM == 0) return 0;

        const int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) *
            static_cast<int64_t>(CeilDiv<2>(params.problemShape.k())) * params.problemShape.n();
        AscendC::GlobalTensor<ElementPrologueB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementPrologueB*)params.ptrB + gmGroupOffsetB);
        auto tensorGmB = tla::MakeTensor(gmB, params.layoutPrologueB, Arch::PositionGM{});

        GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
        const auto tileM = GetTileM(currentM);
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();
        gmB.SetL2CacheHint(CeilDiv(currentM, tileM) == 1
            ? AscendC::CacheMode::CACHE_MODE_DISABLE
            : AscendC::CacheMode::CACHE_MODE_NORMAL);

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            if (blockCoord.n() % nSlices != nSlice) continue;
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            auto blockTensorB = GetTile(
                tensorGmB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            blockPrologue(blockTensorB, actualBlockShape, prologueParams);
        }
        return blockCount;
    }

    /// Each lane processes a strided list of active experts. Keep the mapping
    /// lane-local so gate-up, SwiGLU, and down can retain their pipeline.
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t laneCount = params.tileN;
        if (laneCount == 0) return;
        const uint32_t activeCount = Min(
            static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
        if (activeCount == 0) return;
        // When active experts are few, divide each expert's independent N
        // tiles among otherwise idle lanes. AIC and AIV use the same mapping.
        const uint32_t nSlices = params.splitN
            ? Min(CeilDiv(laneCount, activeCount), CeilDiv(params.problemShape.n(), L1_TILE_N))
            : 1;
        for (uint32_t task = params.tileId; task < activeCount * nSlices; task += laneCount) {
            const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(task / nSlices + 1));
            RunAicBlocks(params, blockMmad, tensorC, groupList, groupIdx,
                         task % nSlices, nSlices);
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        using PrologueParams = typename BlockPrologue::Params;
        PrologueParams prologueParams{L1TileShape{}, params.layoutPrologueB, false, resource};
        BlockPrologue blockPrologue(prologueParams);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t laneCount = params.tileN;
        if (laneCount == 0) return;
        const uint32_t activeCount = Min(
            static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
        if (activeCount == 0) return;
        const uint32_t nSlices = params.splitN
            ? Min(CeilDiv(laneCount, activeCount), CeilDiv(params.problemShape.n(), L1_TILE_N))
            : 1;
        for (uint32_t task = params.tileId; task < activeCount * nSlices; task += laneCount) {
            const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(task / nSlices + 1));
            RunAivBlocks(params, blockPrologue, prologueParams, groupList, groupIdx,
                         task % nSlices, nSlices);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    uint32_t GetTileM(uint32_t mSize)
    {
        if (mSize <= L1_TILE_M) {
            return L1_TILE_M;
        } else {
            uint32_t tileNum = CeilDiv(mSize, L1_TILE_M);
            return CeilDiv((mSize / tileNum), TILE_M_ALIGNMENT) * TILE_M_ALIGNMENT;
        }
    }

    Arch::Resource<ArchTag> resource;

    constexpr static uint8_t AIC_SYNC_AIV_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t TILE_M_ALIGNMENT = 16;
};

#endif // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_HPP
