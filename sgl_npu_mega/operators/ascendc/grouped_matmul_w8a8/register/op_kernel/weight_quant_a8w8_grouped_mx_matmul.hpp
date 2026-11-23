/**
 * A8W8 Grouped MX Matmul Kernel
 * A: FP8_E4M3, B: FP8_E4M3, Scale: FP8_E8M0, C: BF16
 */

#ifndef CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W8_GROUPED_MX_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W8_GROUPED_MX_MATMUL_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class ElementGroupList_,
          bool CompactExperts>
class A8W8GroupedMxMatmul {
public:
    using BlockMmad = BlockMmad_;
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
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = ElementGroupList_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    struct Params {
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t tileId;
        uint32_t tileN;
        GM_ADDR ptrGroupList;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrBias;
        GM_ADDR ptrActiveExperts{nullptr};

        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, uint32_t problemCount_, 
            uint32_t tileId_, uint32_t tileN_,
            GM_ADDR ptrGroupList_, GM_ADDR ptrA_,
            LayoutA layoutA_, GM_ADDR ptrB_, LayoutB layoutB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA layoutMxScaleA_, GM_ADDR ptrMxScaleB_, LayoutMxScaleB layoutMxScaleB_, GM_ADDR ptrC_,
            LayoutC layoutC_, GM_ADDR ptrBias_ = nullptr)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              tileId(tileId_), tileN(tileN_),
              ptrGroupList(ptrGroupList_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrB(ptrB_),
              layoutB(layoutB_),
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
        uint8_t* ptrGroupList;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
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
        return AscendC::Std::is_one_of_v<ElementA, float8_e4m3_t, float8_e5m2_t> &&
               AscendC::Std::is_one_of_v<ElementB, float8_e4m3_t, float8_e5m2_t> &&
               std::is_same_v<ElementMxScaleA, float8_e8m0_t> && 
               std::is_same_v<ElementMxScaleB, float8_e8m0_t>;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        Params params{args.problemShape,   args.problemCount, args.tileId,      args.tileN,
                      args.ptrGroupList,   args.ptrA,
                      args.layoutA,        args.ptrB,         args.layoutB,     args.ptrMxScaleA,
                      args.layoutMxScaleA, args.ptrMxScaleB,  args.layoutMxScaleB, args.ptrC,
                      args.layoutC,        args.ptrBias};
        return params;
    }

    CATLASS_DEVICE
    A8W8GroupedMxMatmul()
    {
        if constexpr (tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
    }

    CATLASS_DEVICE
    ~A8W8GroupedMxMatmul()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);

        if constexpr (CompactExperts) {
            AscendC::GlobalTensor<int32_t> activeExperts;
            activeExperts.SetGlobalBuffer((__gm__ int32_t *)params.ptrActiveExperts);
            const uint32_t activeCount = Min(
                static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
            if (activeCount == 0 || params.tileN == 0) return;

            // Spread each active expert's independent output columns over idle lanes.
            const uint32_t nBlocks = CeilDiv(params.problemShape.n(), L1_TILE_N);
            const uint32_t nSlices = Min(CeilDiv(params.tileN, activeCount), nBlocks);
            for (uint32_t task = params.tileId; task < activeCount * nSlices; task += params.tileN) {
                const uint32_t groupIdx = activeExperts.GetValue(task / nSlices + 1);
                const uint32_t slice = task % nSlices;
                const uint32_t nBegin = (nBlocks * slice / nSlices) * L1_TILE_N;
                const uint32_t nEnd = Min((nBlocks * (slice + 1) / nSlices) * L1_TILE_N,
                                          params.problemShape.n());
                RunExpert(params, blockMmad, groupIdx, nBegin, nEnd);
            }
        } else if (params.tileId < params.problemCount) {
            RunExpert(params, blockMmad, params.tileId, 0, params.problemShape.n());
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void RunExpert(Params const& params, BlockMmad &blockMmad, uint32_t groupIdx,
                   uint32_t nBegin, uint32_t nEnd)
    {
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);

        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);

        uint32_t currentCumsum = groupList.GetValue(groupIdx);
        uint32_t prevCumsum = (groupIdx == 0) ? 0 : groupList.GetValue(groupIdx - 1);
        uint32_t currentM = currentCumsum - prevCumsum;
        if (currentM == 0) return;

        int64_t totalM = static_cast<int64_t>(prevCumsum);

        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        int64_t mxScaleAlignedK =
            static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(params.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);
        int64_t gmGroupOffsetMxScaleA = static_cast<int64_t>(prevCumsum) * mxScaleAlignedK;
        int64_t gmGroupOffsetMxScaleB = static_cast<int64_t>(groupIdx) * mxScaleAlignedK * params.problemShape.n();
        
        int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) * 
            static_cast<int64_t>(params.problemShape.k()) * params.problemShape.n();

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB[gmGroupOffsetB], params.layoutB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        GemmCoord inGroupProblemShape{currentM, nEnd - nBegin, params.problemShape.k()};
        auto tileM = GetTileM(currentM);

        auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScaleA, layout::RowMajor, false>(
            inGroupProblemShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(inGroupProblemShape.k()));

        BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB + gmGroupOffsetMxScaleB);

        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA + gmGroupOffsetMxScaleA);

        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

        for (uint32_t loopIdx = 0; loopIdx < coreLoops; ++loopIdx) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);
            const uint32_t nOffset = nBegin + blockCoord.n() * L1_TILE_N;

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(totalM + blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));

            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, nOffset),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));

            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(totalM + blockCoord.m() * tileM, nOffset),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));

            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, nOffset),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));

            blockMmad(
                tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape, 
                tensorBlockMxScaleA, tensorBlockMxScaleB);
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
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
    constexpr static uint16_t TILE_M_ALIGNMENT = 16;
};

#endif // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_WEIGHT_QUANT_A8W8_GROUPED_MX_MATMUL_HPP
