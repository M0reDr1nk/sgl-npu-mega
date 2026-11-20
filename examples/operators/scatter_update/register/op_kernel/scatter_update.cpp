/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ScatterUpdate Kernel - 支持 FP32/BF16/INT8/FP8
 */

#include "scatter_update.h"

using namespace AscendC;
using namespace mk::operators;

template class KernelScatterUpdate<float>;
template class KernelScatterUpdate<bfloat16_t>;
template class KernelScatterUpdate<int8_t>;

extern "C" __attribute__((noinline)) __aicore__ void scatter_update_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR data    = (GM_ADDR)(args_ptr[0]);
    GM_ADDR indices = (GM_ADDR)(args_ptr[1]);
    GM_ADDR updates = (GM_ADDR)(args_ptr[2]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[3]);

    const __gm__ ScatterUpdateTilingData* tiling = (const __gm__ ScatterUpdateTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    if (dtypeKey == 1) {
        // FP8 / int8 / uint8
        KernelScatterUpdate<int8_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    } else if (dtypeKey == 2) {
        // bf16 / fp16
        KernelScatterUpdate<bfloat16_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    } else {
        // float32
        KernelScatterUpdate<float> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void scatter_update()
{
    scatter_update_impl(nullptr, nullptr, 0, 0);
}