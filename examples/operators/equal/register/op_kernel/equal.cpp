/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Equal Kernel 入口 - aclnnGeScalar (== 分支)
 */

#include "equal.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void equal_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(ios_ptr[0]);   // input  x(INT32, [N])
    GM_ADDR y = (GM_ADDR)(ios_ptr[1]);   // output y(U8/BOOL, [N])

    const __gm__ EqualTilingData* tiling = (const __gm__ EqualTilingData*)args;

    KernelEqual op;
    op.Init(x, y, tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void equal()
{
    equal_impl(nullptr, nullptr, 0, 0);
}
