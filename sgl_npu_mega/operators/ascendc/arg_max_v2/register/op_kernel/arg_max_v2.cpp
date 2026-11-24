/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ArgMaxV2 Kernel - 支持 FP16/FP32/BF16
 */

#include "pk_kernel_args.h"
#include "arg_max_v2.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__
void tiled_arg_max_v2_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    uint64_t logits = ios_ptr[0];
    uint64_t tokenIds = ios_ptr[1];

    __gm__ ArgMaxV2OpArgs* tilingDataPtr = (__gm__ ArgMaxV2OpArgs*)args;
    ArgMaxV2OpArgs tilingData;
    tilingData.batch       = tilingDataPtr->batch;
    tilingData.vocabSize   = tilingDataPtr->vocabSize;
    tilingData.strideBatch = tilingDataPtr->strideBatch;
    tilingData.inputDtype  = tilingDataPtr->inputDtype;

    // tCnt = 该算子本次下发的 tile 总数, 传给 kernel 用于自适应行映射。
    if (tilingData.inputDtype == ARG_MAX_V2_DTYPE_FP16) {
        KernelArgMaxV2<half> op;
        op.Init((__gm__ const half*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (tilingData.inputDtype == ARG_MAX_V2_DTYPE_BF16) {
        KernelArgMaxV2<bfloat16_t> op;
        op.Init((__gm__ const bfloat16_t*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else {
        KernelArgMaxV2<float> op;
        op.Init((__gm__ const float*)logits, (__gm__ int32_t*)tokenIds, tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_arg_max_v2()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_arg_max_v2_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}