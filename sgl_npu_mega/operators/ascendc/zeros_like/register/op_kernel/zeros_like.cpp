/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ZerosLike Kernel 入口 - aclnnInplaceZero_ZerosLikeAiCore_ZerosLike
 */

#include "pk_kernel_args.h"
#include "zeros_like.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void zeros_like_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR y = (GM_ADDR)(ios_ptr[1]);

    const __gm__ ZerosLikeTilingData* tiling = (const __gm__ ZerosLikeTilingData*)args;

    KernelZerosLike op;
    op.Init(x, y, tiling, tId, tCnt);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
}

extern "C" __global__ __aicore__ void zeros_like()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    zeros_like_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
