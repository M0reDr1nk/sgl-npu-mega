#include "moe_sort_one_core.h"
#include "moe_expert_tokens_count.h"
#include "moe_common.h"

using namespace MoeSortExpertIdxAndTokenCount;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_sort_expertidx_and_token_count_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tileIdx, uint16_t tileNum)
{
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
    TPipe pipe;
    MoeSortOneCore sortOp;
    sortOp.Init(expertIdx, expandedRowIdx, sortExpertAndTokenCount, tilingDataConstPtr, &pipe, tileIdx, tileNum);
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
