/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Index Kernel 入口 - aclnnIndex_IndexAiCore_Index
 */

#include "pk_kernel_args.h"
#include "index.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void index_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x       = (GM_ADDR)(ios_ptr[0]);   // input  x(INT32/BF16, [D, inner])
    GM_ADDR indices = (GM_ADDR)(ios_ptr[1]);   // input  indices(INT32/INT64, [M])
    GM_ADDR y       = (GM_ADDR)(ios_ptr[2]);   // output y(与 x 同 dtype, [M, inner])
    GM_ADDR yBefore = (GM_ADDR)(ios_ptr[3]);   // output 加 1 前的结果 (仅 INT32 写入)

    const __gm__ IndexTilingData* tiling = (const __gm__ IndexTilingData*)args;

    // x/y 为 INT32 或 BF16; indices 为 INT32 或 INT64
    bool i32indices = (tiling->indicesDtypeSize == 4);
    if (tiling->inputDtypeKey == 1) {          // INT32
        if (i32indices) {
            KernelIndex<int32_t, int32_t> op;
            op.Init(x, indices, y, yBefore, tiling, tId, tCnt);
            pk_runtime::OperatorWait(sysArgs);
            op.Process();
        } else {
            KernelIndex<int32_t, int64_t> op;
            op.Init(x, indices, y, yBefore, tiling, tId, tCnt);
            pk_runtime::OperatorWait(sysArgs);
            op.Process();
        }
    } else {                                   // BF16
        if (i32indices) {
            KernelIndex<bfloat16_t, int32_t> op;
            op.Init(x, indices, y, yBefore, tiling, tId, tCnt);
            pk_runtime::OperatorWait(sysArgs);
            op.Process();
        } else {
            KernelIndex<bfloat16_t, int64_t> op;
            op.Init(x, indices, y, yBefore, tiling, tId, tCnt);
            pk_runtime::OperatorWait(sysArgs);
            op.Process();
        }
    }
}

extern "C" __global__ __aicore__ void index()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    index_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
