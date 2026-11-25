/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Slice Kernel - 沿列方向切分成两个输出
 */

#include "pk_kernel_args.h"
#include "slice.h"

using namespace AscendC;
using namespace mk::operators;

// ===== 外部接口 =====
extern "C" __attribute__((noinline)) __aicore__ void slice_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x  = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y1 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y2 = (GM_ADDR)(args_ptr[2]);

    const __gm__ SliceTilingData* tiling = (const __gm__ SliceTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    if (dtypeKey == 1) {
        KernelSlice<float> op;
        op.Init(x, y1, y2, tiling, tId, tCnt);
        op.Process();
    } else if (dtypeKey == 2) {
        KernelSlice<bfloat16_t> op;
        op.Init(x, y1, y2, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelSlice<half> op;
        op.Init(x, y1, y2, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void slice()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    slice_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}