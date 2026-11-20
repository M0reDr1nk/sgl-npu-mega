/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SelectV2 (SWhere) Kernel 入口 - aclnnSWhere_SelectV2
 */

#include "select_v2.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void select_v2_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR cond     = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR trueVal  = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR falseVal = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR y        = (GM_ADDR)(ios_ptr[3]);

    const __gm__ SelectV2TilingData* tiling = (const __gm__ SelectV2TilingData*)args;

    if (tiling->dtypeKey == 1) {
        KernelSelectV2<int32_t> op;
        op.Init(cond, trueVal, falseVal, y, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelSelectV2<bfloat16_t> op;
        op.Init(cond, trueVal, falseVal, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void select_v2()
{
    select_v2_impl(nullptr, nullptr, 0, 0);
}
