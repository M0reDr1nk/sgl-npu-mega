// #include "moe_sort_one_core.h"
// #include "moe_src_to_dst_op.h"
#include "moe_v3_gather_mxfp8_quant.h"
// #include "moe_expert_tokens_count.h"
#include "moe_common.h"

using namespace MoeInitRoutingV3;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_v3_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tileIdx, uint16_t tileNum)
{
    // ios layout (schema: inputs x,expertIdx,expertIdx,workspace; outputs expandedX,expandedRowIdx,expandedExpertIdx):
    //   io[0]=x, io[1]=expertIdx, io[2]=expertIdx, io[3]=workspace,
    //   io[4]=expandedX, io[5]=expandedRowIdx, io[6]=expandedExpertIdx
    // assist is read from moe_common.h __gm__ const (only used by tilingkey=1/3)
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR expertIdx = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR sortExpertAndTokenCount = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR expandedX = (GM_ADDR)(ios_ptr[4]);
    GM_ADDR expandedScale = (GM_ADDR)(ios_ptr[5]);

    if (args == nullptr) {
        return;
    }

    __gm__ MoeInitRoutingV3TilingData *tilingData_ptr = (__gm__ MoeInitRoutingV3TilingData *)args;

    MoeInitRoutingV3TilingData tilingData;
    InitTilingData(args, &tilingData);
    const MoeInitRoutingV3TilingData *tilingDataConstPtr = &tilingData;
    pipe_barrier(PIPE_ALL);
    TPipe pipe;

    // Native GLM-5.2 quantizes the routed BF16 rows with
    // npu_dynamic_mx_quant(scaleAlg=0), whose OCP path does not clamp amax.
    MoeGatherOutMxfp8Quant<bfloat16_t, fp8_e4m3fn_t, false> gatherMxfp8QuantOp;
    gatherMxfp8QuantOp.Init(x, sortExpertAndTokenCount, expandedRowIdx, expandedX, expandedScale, tilingDataConstPtr, &pipe, tileIdx, tileNum);
    gatherMxfp8QuantOp.Process();
    pipe_barrier(PIPE_ALL);

}

extern "C" __global__ __aicore__ void moe_init_routing_v3()
{
}
