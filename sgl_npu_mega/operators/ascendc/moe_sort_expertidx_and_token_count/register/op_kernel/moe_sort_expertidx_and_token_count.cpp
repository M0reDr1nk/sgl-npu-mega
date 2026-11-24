#include "pk_kernel_args.h"
#include "moe_sort_one_core.h"
#include "moe_expert_tokens_count.h"
#include "moe_common.h"
#ifdef ENABLE_PLATFORM_A5
#include "moe_sort_histogram.h"
#endif

using namespace MoeSortExpertIdxAndTokenCount;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_sort_expertidx_and_token_count_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // return;
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR expertIdx = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR sortExpertAndTokenCount = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR expandedExpertTokensCount = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR activeExperts = (GM_ADDR)(ios_ptr[4]);

    if (args == nullptr) {
        return;
    }

    __gm__ MoeSortExpertIdxAndTokenCountTilingData *tilingData_ptr = (__gm__ MoeSortExpertIdxAndTokenCountTilingData *)args;

    MoeSortExpertIdxAndTokenCountTilingData tilingData;
    InitTilingData(args, &tilingData);
    const MoeSortExpertIdxAndTokenCountTilingData *tilingDataConstPtr = &tilingData;

#ifdef ENABLE_PLATFORM_A5
    // The histogram path replaces the legacy scalar loops with Sort/vector
    // primitives (see moe_sort_histogram.h). It covers any (n, k, E) that fits
    // one Sort pass (tiling gates at MOE_SORT_HISTOGRAM_MAX_NK) and keeps the
    // dropPadMode==0 K-major row-map contract. The feature switch is
    // independent of coreNum, which remains the real core count used by the
    // rest of the tiling data.
    //
    // MOE_SORT_HISTOGRAM_TILE_COUNT is the op's actual launched tile count
    // (= the register-side `activeCoreNum`), NOT the number of outputs: the
    // four `TileSize` entries in register_moe_sort_expertidx_and_token_count.cpp
    // are one partition spec per output, and the builder derives the tile count
    // from a single output's partition. The whole histogram path runs on
    // tileIdx == 0, so the gate must compare against the real width or the fast
    // path is silently skipped and the legacy scalar path runs instead.
    const int64_t histogramNk = tilingData.n * tilingData.k;
    // ComputeKMajor derives token = f / k from an fp32 reciprocal plus one
    // residual correction (see moe_sort_histogram.h). That is exact only when
    // 1/k is representable in fp32, i.e. when k is a power of two: for 280 of the
    // k values reachable at nk <= 4096 (41, 47, 55, 61, 82, ...; 568 of all
    // k in [1, 4096]) fl(1/k) rounds below 1/k, so k * fl(1/k) < 1, the residual
    // correction cannot recover, and an f that is a multiple of k is decoded one
    // token low. kMajor then becomes
    // (f - token*k) * n + token = k * n + (f/k - 1) >= nk, which is outside the
    // bijection sort #2 relies on -> expandedRowIdx is silently mis-mapped while
    // every value stays in range (no OOB, no crash, wrong routing).
    // k=8 (GLM-5.2) is a power of two and therefore exact. Keep non-power-of-two
    // k on the legacy path, which uses integer div/mod and is exact for any k,
    // instead of widening this predicate.
    const int64_t histogramK = tilingData.k;
    const bool histogramKExact =
        histogramK >= 1 && (histogramK & (histogramK - 1)) == 0;
    bool useHistogramPath = tilingData.n >= 1 && tilingData.k >= 1 &&
        histogramNk >= 1 && histogramNk <= MOE_SORT_HISTOGRAM_MAX_NK &&
        histogramKExact &&
        tilingData.actualExpertNum >= 1 &&
        tilingData.actualExpertNum == tilingData.expertEnd &&
        tilingData.expertStart == 0 && tilingData.dropPadMode == 0 &&
        tilingData.coreNum == 1 && tilingData.enableMoeSortHistogram == 1 &&
        tileNum == MOE_SORT_HISTOGRAM_TILE_COUNT;
    if (useHistogramPath) {
        if (tileIdx == 0) {
            TPipe pipe;
            MoeSortHistogram sortOp;
            sortOp.Init(expertIdx, expandedRowIdx, expandedExpertTokensCount, activeExperts,
                        sortExpertAndTokenCount, tilingDataConstPtr, &pipe);
            pk_runtime::OperatorWait(sysArgs);
            // Keep the public workspace count region deterministic on reuse.
            GlobalTensor<int32_t> countScratch;
            countScratch.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(sortExpertAndTokenCount) + 2 * histogramNk,
                tilingData.actualExpertNum);
            InitGlobalMemory(countScratch, tilingData.actualExpertNum, 0);
            SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
            sortOp.Process();
        } else {
            // Idle tiles still owe their inline dependency sync (cond accounting).
            pk_runtime::OperatorWait(sysArgs);
        }
        return;
    }
#endif

    TPipe pipe;
    MoeSortOneCore sortOp;
    sortOp.Init(expertIdx, expandedRowIdx, sortExpertAndTokenCount, tilingDataConstPtr, &pipe, tileIdx, tileNum);
    pk_runtime::OperatorWait(sysArgs);
    sortOp.Process(tileIdx, tileNum);
    AscendC::PipeBarrier<PIPE_ALL>();

    MoeExpertTokensCount expertTokensCountOp;
    expertTokensCountOp.Init(expandedExpertTokensCount, activeExperts,
        sortExpertAndTokenCount, tilingDataConstPtr, &pipe);
    expertTokensCountOp.Process(tileIdx, tileNum);
}

extern "C" __global__ __aicore__ void moe_sort_expertidx_and_token_count()
{
}
