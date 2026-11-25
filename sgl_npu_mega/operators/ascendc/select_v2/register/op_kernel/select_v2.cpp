/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SelectV2 (SWhere) Kernel 入口 - aclnnSWhere_SelectV2
 */

#include "pk_kernel_args.h"
#include "select_v2.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void select_v2_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR cond     = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR trueVal  = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR falseVal = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR y        = (GM_ADDR)(ios_ptr[3]);

    const __gm__ SelectV2TilingData* tiling = (const __gm__ SelectV2TilingData*)args;

    if (tiling->dtypeKey == 1) {
        KernelSelectV2<int32_t> op;
        op.Init(cond, trueVal, falseVal, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else {
        KernelSelectV2<bfloat16_t> op;
        op.Init(cond, trueVal, falseVal, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void select_v2()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    select_v2_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
