/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ConcatD Kernel - 沿列方向拼接两个张量
 */

#include "concat_D.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ 
void concat_D_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                   uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x1 = (GM_ADDR)(args_ptr[0]);
    GM_ADDR x2 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y  = (GM_ADDR)(args_ptr[2]);

    __gm__ ConcatOpTilingData* tilingData = (__gm__ ConcatOpTilingData*)args;

    KernelConcatD<bfloat16_t> op;
    op.Init(x1, x2, y, tilingData, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void concat_D()
{
    concat_D_impl(nullptr, nullptr, 0, 0);
}