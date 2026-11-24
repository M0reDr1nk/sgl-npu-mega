/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Equal Kernel 入口 - aclnnGeScalar (== 分支)
 */

#include "pk_kernel_args.h"
#include "equal.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void equal_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);   // input  x(INT32, [N])
    GM_ADDR y = (GM_ADDR)(ios_ptr[1]);   // output y(U8/BOOL, [N])

    const __gm__ EqualTilingData* tiling = (const __gm__ EqualTilingData*)args;

    KernelEqual op;
    op.Init(x, y, tiling, tId, tCnt);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
}

extern "C" __global__ __aicore__ void equal()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    equal_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
