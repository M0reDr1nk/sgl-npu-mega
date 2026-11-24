#include "pk_kernel_args.h"
#include "moe_v3_gather_mxfp8_quant.h"
#include "moe_v3_token_scatter.h"
#include "moe_common.h"

using namespace MoeInitRoutingV3;
using namespace TileOps;

#define DTYPE_X half

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_v3_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios layout (schema: inputs x, expertIdx, expandedRowIdx, sortExpertAndTokenCount;
    // outputs expandedX, expandedScale):
    //   io[0]=x, io[1]=expertIdx, io[2]=expandedRowIdx (K-major inverse map),
    //   io[3]=sortExpertAndTokenCount (moe_sort workspace), io[4]=expandedX, io[5]=expandedScale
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
    pk_runtime::OperatorWait(sysArgs);
    MoeGatherOutMxfp8Quant<bfloat16_t, fp8_e4m3fn_t, false> gatherMxfp8QuantOp;
    gatherMxfp8QuantOp.Init(x, sortExpertAndTokenCount, expandedX, expandedScale, tilingDataConstPtr, &pipe, tileIdx, tileNum);
#ifdef ENABLE_PLATFORM_A5
    // Single dispatch decision point. ProcessTokenScatter self-gates on dropPadMode,
    // the topK capacity bound and the inverse-map sanity, and calls Process() itself
    // when the routing data does not qualify. The shape gate that used to live here
    // (n==64 && k==8 && cols==6144) is gone on purpose: it duplicated a second gate
    // inside the header, so fixing only one of them silently kept the 8x-redundant
    // generic path for every other geometry.
    gatherMxfp8QuantOp.ProcessTokenScatter(expandedRowIdx);
#else
    gatherMxfp8QuantOp.Process();
#endif
    pipe_barrier(PIPE_ALL);

}

extern "C" __global__ __aicore__ void moe_init_routing_v3()
{
}
