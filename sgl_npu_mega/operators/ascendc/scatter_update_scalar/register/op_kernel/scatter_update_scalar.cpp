/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ScatterUpdateScalar Kernel 入口 - 支持 FP32/BF16/INT8/INT32/INT64/FP8
 * ios 槽位：[data, updates, y] （2 输入 + 1 输出，indices 为 attr 标量）。
 * y 可由图内存规划器分配到与 data 不同的地址，kernel 必须写 y。
 */

#include "pk_kernel_args.h"
#include "scatter_update_scalar.h"

using namespace AscendC;
using namespace mk::operators;

template class KernelScatterUpdateScalar<float>;
template class KernelScatterUpdateScalar<bfloat16_t>;
template class KernelScatterUpdateScalar<int8_t>;
template class KernelScatterUpdateScalar<int32_t>;
template class KernelScatterUpdateScalar<int64_t>;

extern "C" __attribute__((noinline)) __aicore__ void scatter_update_scalar_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    const __gm__ ScatterUpdateScalarTilingData* tiling =
        (const __gm__ ScatterUpdateScalarTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    // ios = [data, updates, y]（indices 为 attr 标量，不占槽位）
    // CCE 不允许在同一声明里带 __gm__ 属性的多变量，故逐条带初始化。
    GM_ADDR data    = (GM_ADDR)(args_ptr[0]);
    GM_ADDR updates = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[2]);

    if (dtypeKey == 1) {
        // FP8 / int8 / uint8
        KernelScatterUpdateScalar<int8_t> op;
        op.Init(data, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypeKey == 2) {
        // bf16 / fp16
        KernelScatterUpdateScalar<bfloat16_t> op;
        op.Init(data, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypeKey == 4) {
        // int32
        KernelScatterUpdateScalar<int32_t> op;
        op.Init(data, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypeKey == 5) {
        // int64
        KernelScatterUpdateScalar<int64_t> op;
        op.Init(data, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else {
        // float32
        KernelScatterUpdateScalar<float> op;
        op.Init(data, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void scatter_update_scalar()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    scatter_update_scalar_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
