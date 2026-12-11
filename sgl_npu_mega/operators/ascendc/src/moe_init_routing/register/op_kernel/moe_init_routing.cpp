/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MoeInitRouting Kernel entry.
 */

#include "pk_kernel_args.h"
#include "moe_init_routing.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    if (args == nullptr) {
        return;
    }
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // ios layout (schema: inputs x, scale, expert_ids;
    // outputs expanded_x, expanded_scale, expanded_row_idx, expert_counts):
    //   io[0]=x, io[1]=scale, io[2]=expert_ids,
    //   io[3]=expanded_x, io[4]=expanded_scale, io[5]=expanded_row_idx,
    //   io[6]=expert_counts
    __gm__ uint64_t *ios = (__gm__ uint64_t *)packedArgs;
    GM_ADDR x = (GM_ADDR)(ios[0]);
    GM_ADDR scale = (GM_ADDR)(ios[1]);
    GM_ADDR expertIds = (GM_ADDR)(ios[2]);
    GM_ADDR expandedX = (GM_ADDR)(ios[3]);
    GM_ADDR expandedScale = (GM_ADDR)(ios[4]);
    GM_ADDR inverse = (GM_ADDR)(ios[5]);
    GM_ADDR counts = (GM_ADDR)(ios[6]);

    const __gm__ MoeInitRoutingTilingData *tiling =
        (const __gm__ MoeInitRoutingTilingData *)args;

    KernelMoeInitRouting op;
    op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts,
            tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void moe_init_routing()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_init_routing_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
