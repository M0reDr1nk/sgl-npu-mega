/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Cumsum Kernel - 支持 INT32/INT64
 */

#include "pk_kernel_args.h"
#include "cumsum.h"

using namespace AscendC;

template class Cumsum::KernelCumsumVec<int64_t>;
template class Cumsum::KernelCumsumVec<int32_t>;

extern "C" __attribute__((noinline)) __aicore__ void cumsum_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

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
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    cumsum_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}