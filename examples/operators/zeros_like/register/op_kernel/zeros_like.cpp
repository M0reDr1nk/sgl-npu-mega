/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ZerosLike Kernel 入口 - aclnnInplaceZero_ZerosLikeAiCore_ZerosLike
 */

#include "zeros_like.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void zeros_like_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR y = (GM_ADDR)(ios_ptr[1]);

    const __gm__ ZerosLikeTilingData* tiling = (const __gm__ ZerosLikeTilingData*)args;

    KernelZerosLike op;
    op.Init(x, y, tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void zeros_like()
{
    zeros_like_impl(nullptr, nullptr, 0, 0);
}
