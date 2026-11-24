/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ConcatD Kernel - 沿列方向拼接两个张量
 */

#include "pk_kernel_args.h"
#include "concat_D.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ 
void concat_D_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x1 = (GM_ADDR)(args_ptr[0]);
    GM_ADDR x2 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y  = (GM_ADDR)(args_ptr[2]);

    __gm__ ConcatOpTilingData* tilingData = (__gm__ ConcatOpTilingData*)args;

    KernelConcatD<bfloat16_t> op;
    op.Init(x1, x2, y, tilingData, tId, tCnt);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
}

extern "C" __global__ __aicore__ void concat_D()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    concat_D_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}