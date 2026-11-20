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

#ifndef CATLASS_GEMM_KERNEL_A8W4_MX_BATCHED_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_A8W4_MX_BATCHED_MATMUL_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// Batched A8W4 MX matmul kernel. Compute C = (MxScaleA x A) * (MxScaleB x B) + Bias.
template <class BlockMmad_, class BlockPrologue_, class BlockEpilogue_, class BlockScheduler_>
class A8W4MxBatchedMatmul {
public:
    using BlockMmad = BlockMmad_;
    using BlockPrologue = BlockPrologue_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementPrologueB = typename BlockMmad::TileCopy::ElementPrologueB;
    using LayoutPrologueB = typename BlockMmad::TileCopy::LayoutPrologueB;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L1B_STAGES = 2;

    struct Params {
        uint32_t batchCount;
        uint32_t tId;
        uint32_t tCnt;
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        int64_t strideA;
        GM_ADDR ptrB;
        LayoutPrologueB layoutPrologueB;
        int64_t strideB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        int64_t strideMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        int64_t strideMxScaleB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        int64_t strideC;
        GM_ADDR ptrBias;
        int64_t strideBias;

        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            uint32_t batchCount_, uint32_t tId_, uint32_t tCnt_, 
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, int64_t strideA_,
            GM_ADDR ptrB_, LayoutPrologueB layoutPrologueB_, int64_t strideB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA layoutMxScaleA_, int64_t strideMxScaleA_, GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB layoutMxScaleB_, int64_t strideMxScaleB_, GM_ADDR ptrC_, LayoutC layoutC_, int64_t strideC_,
            GM_ADDR ptrBias_ = nullptr, int64_t strideBias_ = 0)
            : batchCount(batchCount_),
              tId(tId_),
              tCnt(tCnt_),
              problemShape(problemShape_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              strideA(strideA_),
              ptrB(ptrB_),
              layoutPrologueB(layoutPrologueB_),
              strideB(strideB_),
              ptrMxScaleA(ptrMxScaleA_),
              layoutMxScaleA(layoutMxScaleA_),
              strideMxScaleA(strideMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_),
              layoutMxScaleB(layoutMxScaleB_),
              strideMxScaleB(strideMxScaleB_),
              ptrC(ptrC_),
              layoutC(layoutC_),
              strideC(strideC_),
              ptrBias(ptrBias_),
              strideBias(strideBias_)
        {}
    };

    struct Arguments {
        uint32_t batchCount;
        uint32_t tId;
        uint32_t tCnt;
        GemmCoord problemShape;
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
        return args.batchCount > 0 && args.problemShape.m() > 0 && args.problemShape.n() > 0 &&
               args.problemShape.k() > 0 && args.problemShape.k() % 2 == 0;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        int64_t m = static_cast<int64_t>(args.problemShape.m());
        int64_t n = static_cast<int64_t>(args.problemShape.n());
        int64_t k = static_cast<int64_t>(args.problemShape.k());
        int64_t mxScaleAlignedK =
            static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(args.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);
        int64_t strideB;
        if constexpr (std::is_same_v<LayoutPrologueB, layout::Weight4BitnZ>) {
            strideB = RoundUp<32>(k) * RoundUp<16>(n) / 2;
        } else {
            strideB = CeilDiv<2>(k) * n;
        }

        return Params{
            args.batchCount, args.tId, args.tCnt, 
            args.problemShape, 
            args.ptrA, args.layoutA, m * k, 
            args.ptrB, args.layoutPrologueB, strideB, 
            args.ptrMxScaleA, args.layoutMxScaleA, m * mxScaleAlignedK, 
            args.ptrMxScaleB, args.layoutMxScaleB, mxScaleAlignedK * n, 
            args.ptrC, args.layoutC, m * n, 
            args.ptrBias, n};
    }

    CATLASS_DEVICE
    A8W4MxBatchedMatmul()
    {
        if constexpr (tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
        if ASCEND_IS_AIC {
            for (uint32_t i = 0; i < L1B_STAGES; ++i) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + i);
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX + i);
            }
        }
    }

    CATLASS_DEVICE
    ~A8W4MxBatchedMatmul()
    {
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < L1B_STAGES; ++i) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + i);
            }
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler scheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = scheduler.GetCoreLoops();
        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);

        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        auto layoutBias = tla::MakeLayout(params.problemShape.n());

        uint32_t coreIdx = params.tId;
        uint32_t coreNum = params.tCnt;
        uint32_t startCoreIdx = 0;
        uint32_t totalM = params.batchCount * params.problemShape.m();
        auto batchLayoutA = tla::MakeLayout(
            tla::MakeShape(totalM, params.problemShape.k()), params.layoutA.stride(),
            tla::MakeShape(totalM, params.problemShape.k()));
        auto batchLayoutC = tla::MakeLayout(
            tla::MakeShape(totalM, params.problemShape.n()), params.layoutC.stride(),
            tla::MakeShape(totalM, params.problemShape.n()));
        auto tensorA = tla::MakeTensor(gmA, batchLayoutA, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, batchLayoutC, Arch::PositionGM{});

        // Keep batches sequential on each paired AIC/AIV worker. The A8W4 prologue exchanges L1 buffers through
        // per-worker cross-core flags, so batch must not be flattened into the launch-time core task space.
        for (uint32_t batchIdx = 0; batchIdx < params.batchCount; ++batchIdx) {
            uint32_t startLoopIdx =
                coreIdx < startCoreIdx ? coreIdx + coreNum - startCoreIdx : coreIdx - startCoreIdx;

            AscendC::GlobalTensor<ElementMxScaleA> gmBatchMxScaleA;
            gmBatchMxScaleA.SetGlobalBuffer(
                (__gm__ ElementMxScaleA*)params.ptrMxScaleA + batchIdx * params.strideMxScaleA);
            AscendC::GlobalTensor<ElementMxScaleB> gmBatchMxScaleB;
            gmBatchMxScaleB.SetGlobalBuffer(
                (__gm__ ElementMxScaleB*)params.ptrMxScaleB + batchIdx * params.strideMxScaleB);

            auto tensorMxScaleA = tla::MakeTensor(gmBatchMxScaleA, params.layoutMxScaleA, Arch::PositionGM{});
            auto tensorMxScaleB = tla::MakeTensor(gmBatchMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);

                auto tensorBlockA = GetTile(
                    tensorA,
                    tla::MakeCoord(
                        batchIdx * params.problemShape.m() + blockCoord.m() * L1_TILE_M,
                        blockCoord.k() * L1_TILE_K),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
                auto tensorBlockMxScaleA = GetTile(
                    tensorMxScaleA,
                    tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                    tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));
                auto tensorBlockMxScaleB = GetTile(
                    tensorMxScaleB,
                    tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));
                auto tensorBlockC = GetTile(
                    tensorC,
                    tla::MakeCoord(
                        batchIdx * params.problemShape.m() + blockCoord.m() * L1_TILE_M,
                        blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                if constexpr (std::is_void_v<ElementBias>) {
                    blockMmad(tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
                } else {
                    AscendC::GlobalTensor<GlobalTensorBiasType> gmBatchBias;
                    gmBatchBias.SetGlobalBuffer(
                        (__gm__ GlobalTensorBiasType*)params.ptrBias + batchIdx * params.strideBias);
                    auto tensorBias = tla::MakeTensor(gmBatchBias, layoutBias, Arch::PositionGM{});
                    auto tensorBlockBias = GetTile(
                        tensorBias, tla::MakeCoord(blockCoord.n() * L1_TILE_N), tla::MakeShape(actualBlockShape.n()));
                    blockMmad(
                        tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB,
                        tensorBlockBias);
                }
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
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

        BlockScheduler scheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = scheduler.GetCoreLoops();

        uint32_t coreIdx = params.tId;
        uint32_t coreNum = params.tCnt;
        uint32_t startCoreIdx = 0;

        // Match the AIC batch order exactly so both sides advance the prologue's L1 stage and flags in lockstep.
        for (uint32_t batchIdx = 0; batchIdx < params.batchCount; ++batchIdx) {
            uint32_t startLoopIdx =
                coreIdx < startCoreIdx ? coreIdx + coreNum - startCoreIdx : coreIdx - startCoreIdx;
            // FP4 uses packed storage. Advance the typed GM pointer by the physical packed-element stride, matching
            // A8W4GroupedMxMatmul, instead of applying a logical tensor offset through GlobalTensor::operator[].
            AscendC::GlobalTensor<ElementPrologueB> gmBatchB;
            gmBatchB.SetGlobalBuffer((__gm__ ElementPrologueB*)params.ptrB + batchIdx * params.strideB);

            auto tensorB = tla::MakeTensor(gmBatchB, params.layoutPrologueB, Arch::PositionGM{});

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
                auto tensorBlockB = GetTile(
                    tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
                blockPrologue(tensorBlockB, actualBlockShape, prologueParams);
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    Arch::Resource<ArchTag> resource;

    constexpr static uint8_t AIC_SYNC_AIV_MODE = 4;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
};

#endif // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_A8W4_MX_BATCHED_MATMUL_HPP
