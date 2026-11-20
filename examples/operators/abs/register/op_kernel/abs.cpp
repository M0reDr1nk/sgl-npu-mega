/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Abs Kernel - 支持 INT32/FLOAT32
 */

#include "abs.h"

using namespace AscendC;
using namespace mk::operators;

template class KernelAbs<int32_t>;
template class KernelAbs<float>;

extern "C" __attribute__((noinline)) __aicore__ void abs_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[1]);

    const __gm__ AbsTilingData* tiling = (const __gm__ AbsTilingData*)args;

    if (tiling->dtypeKey == 1) {
        KernelAbs<int32_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelAbs<float> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void abs(
    __gm__ uint8_t* ios, __gm__ uint8_t* args)
{
    abs_impl(ios, args, 0, 0);
}