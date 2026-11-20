/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Cumsum Kernel - 支持 INT32/INT64
 */

#include "cumsum.h"

using namespace AscendC;

template class Cumsum::KernelCumsumVec<int64_t>;
template class Cumsum::KernelCumsumVec<int32_t>;

extern "C" __attribute__((noinline)) __aicore__ void cumsum_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[1]);

    const __gm__ mk::operators::CumsumTilingData* tiling = 
        (const __gm__ mk::operators::CumsumTilingData*)args;

    if (tiling->dtypeSize == 8) {
        Cumsum::KernelCumsumVec<int64_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    } else {
        Cumsum::KernelCumsumVec<int32_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void cumsum()
{
    cumsum_impl(nullptr, nullptr, 0, 0);
}