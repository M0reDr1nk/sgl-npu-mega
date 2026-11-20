/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MaskedFill Kernel 入口 - aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill
 */

#include "masked_fill.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void masked_fill_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x     = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR mask  = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR value = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR y     = (GM_ADDR)(ios_ptr[3]);

    const __gm__ MaskedFillTilingData* tiling = (const __gm__ MaskedFillTilingData*)args;

    KernelMaskedFill op;
    op.Init(x, mask, value, y, tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void masked_fill()
{
    masked_fill_impl(nullptr, nullptr, 0, 0);
}
