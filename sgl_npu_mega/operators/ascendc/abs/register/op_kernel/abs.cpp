/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Abs Kernel - 支持 INT32/FLOAT32
 */

#include "pk_kernel_args.h"
#include "abs.h"

using namespace AscendC;
using namespace mk::operators;

template class KernelAbs<int32_t>;
template class KernelAbs<float>;

extern "C" __attribute__((noinline)) __aicore__ void abs_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[1]);

    const __gm__ AbsTilingData* tiling = (const __gm__ AbsTilingData*)args;

    if (tiling->dtypeKey == 1) {
        KernelAbs<int32_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else {
        KernelAbs<float> op;
        op.Init(x, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void abs(
    __gm__ uint8_t* ios, __gm__ uint8_t* args)
{
    const pk_runtime::OperatorCall invocation(args, 0, 0);
    abs_impl_v2((__gm__ const uint64_t *)ios, &invocation.system);
}