#include "pk_kernel_args.h"
#include "moe_init_routing_fullload.h"
#include "moe_sort_one_core.h"
#include "moe_src_to_dst_op.h"
#include "moe_gather_out.h"
#include "moe_gather_out_small_activate_row.h"
#include "moe_common.h"

using namespace MoeInitRouting;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios layout (schema: inputs x,rowIdx,expertIdx,workspace; outputs expandedX,expandedRowIdx,expandedExpertIdx):
    //   io[0]=x, io[1]=rowIdx, io[2]=expertIdx, io[3]=workspace,
    //   io[4]=expandedX, io[5]=expandedRowIdx, io[6]=expandedExpertIdx
    // assist is read from moe_common.h __gm__ const (only used by tilingkey=1/3)
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR rowIdx = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR expertIdx = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR workspace = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR expandedX = (GM_ADDR)(ios_ptr[4]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(ios_ptr[5]);
    GM_ADDR expandedExpertIdx = (GM_ADDR)(ios_ptr[6]);

    if (args == nullptr) {
        return;
    }

    __gm__ MoeInitRoutingTilingData *tilingData_ptr = (__gm__ MoeInitRoutingTilingData *)args;

    MoeInitRoutingTilingData tilingData;
    InitTilingData(args, &tilingData);
    const MoeInitRoutingTilingData *tilingDataConstPtr = &tilingData;

    TPipe pipe;

    if (tilingData.tilingkey == 0) {
        MoeFullLoad<DTYPE_X> op;
        op.Init(x, rowIdx, expertIdx, expandedX, expandedRowIdx, expandedExpertIdx,
                workspace, tilingDataConstPtr, &pipe, tileIdx, tileNum);
        op.Process();
    } else if (tilingData.tilingkey == 1 || tilingData.tilingkey == 3) {
        MoeSortOneCore sortOp;
        sortOp.Init(expertIdx, rowIdx, expandedExpertIdx, workspace, tilingDataConstPtr, &pipe);
        sortOp.Process(tileIdx, tileNum);

        MoeSrcToDstOp srcToDstOp;
        srcToDstOp.Init(expandedRowIdx, workspace, (GM_ADDR)assist, tilingDataConstPtr, &pipe, tileIdx, tileNum);
        srcToDstOp.Process();

        if (tilingData.gatherOutComputeParamsOp.splitFlag == SPLIT_ACTIVATE_ROW) {
            MoeGatherOutSmallActiveRow<DTYPE_X> gatherOp;
            gatherOp.Init(x, workspace, expandedRowIdx, expandedX, tilingDataConstPtr, &pipe, tileIdx, tileNum);
            gatherOp.Process();
        } else {
            MoeGatherOut<DTYPE_X> gatherOp;
            gatherOp.Init(x, expandedRowIdx, expandedX, tilingDataConstPtr, &pipe, tileIdx, tileNum);
            gatherOp.Process();
        }
    }
}

extern "C" __global__ __aicore__ void moe_init_routing()
{
}
