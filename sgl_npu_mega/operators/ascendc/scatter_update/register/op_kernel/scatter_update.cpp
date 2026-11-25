/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ScatterUpdate Kernel - 支持 FP32/BF16/FP16/INT8/UINT8/FP8/INT32/INT64
 * indices 支持 INT32 / INT64 (indicesDtypeSize: 4=I32, 8=I64)
 */

#include "pk_kernel_args.h"
#include "scatter_update.h"

using namespace AscendC;
using namespace mk::operators;

template class KernelScatterUpdate<float, int32_t>;
template class KernelScatterUpdate<float, int64_t>;
template class KernelScatterUpdate<bfloat16_t, int32_t>;
template class KernelScatterUpdate<bfloat16_t, int64_t>;
template class KernelScatterUpdate<int8_t, int32_t>;
template class KernelScatterUpdate<int8_t, int64_t>;
template class KernelScatterUpdate<int32_t, int32_t>;
template class KernelScatterUpdate<int32_t, int64_t>;
template class KernelScatterUpdate<int64_t, int32_t>;
template class KernelScatterUpdate<int64_t, int64_t>;

namespace {

template <typename T>
__aicore__ inline void DispatchIndices(
    GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
    const __gm__ ScatterUpdateTilingData* tiling,
    uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs)
{
    if (tiling->indicesDtypeSize == 4) {
        KernelScatterUpdate<T, int32_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else {
        KernelScatterUpdate<T, int64_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

} // namespace

extern "C" __attribute__((noinline)) __aicore__ void scatter_update_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR data    = (GM_ADDR)(args_ptr[0]);
    GM_ADDR indices = (GM_ADDR)(args_ptr[1]);
    GM_ADDR updates = (GM_ADDR)(args_ptr[2]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[3]);

    const __gm__ ScatterUpdateTilingData* tiling = (const __gm__ ScatterUpdateTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    if (dtypeKey == 1) {
        // FP8 / int8 / uint8
        DispatchIndices<int8_t>(data, indices, updates, y, tiling, tId, tCnt, sysArgs);
    } else if (dtypeKey == 2) {
        // bf16 / fp16
        DispatchIndices<bfloat16_t>(data, indices, updates, y, tiling, tId, tCnt, sysArgs);
    } else if (dtypeKey == 3) {
        // float32
        DispatchIndices<float>(data, indices, updates, y, tiling, tId, tCnt, sysArgs);
    } else if (dtypeKey == 4) {
        // int32
        DispatchIndices<int32_t>(data, indices, updates, y, tiling, tId, tCnt, sysArgs);
    } else {
        // int64 (dtypeKey == 5)
        DispatchIndices<int64_t>(data, indices, updates, y, tiling, tId, tCnt, sysArgs);
    }
}

extern "C" __global__ __aicore__ void scatter_update()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    scatter_update_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
