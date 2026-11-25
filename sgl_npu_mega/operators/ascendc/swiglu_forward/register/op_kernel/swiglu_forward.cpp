/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "swiglu_forward.h"
using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void swiglu_forward_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t* inData = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t* groupList = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t* outData = (__gm__ uint8_t*)(ios_ptr[2]);
    GM_ADDR input_gm = inData;
    GM_ADDR output_gm = outData;
    GM_ADDR groupList_gm = groupList;

    TileOps::SwiGluForwardTilingData tiling;
    __gm__ uint64_t* args_ptr2 = (__gm__ uint64_t*)args;
    tiling.rowLen = (uint32_t)(args_ptr2[0]);
    tiling.colLen = (uint32_t)(args_ptr2[1]);
    tiling.colLenPerTile = (uint32_t)(args_ptr2[2]);
    tiling.tileNumPerLine = (uint32_t)(args_ptr2[3]);
    tiling.basicRowLen = (uint16_t)(args_ptr2[4]);
    tiling.basicColLen = (uint16_t)(args_ptr2[5]);
    tiling.dataType = (uint16_t)(args_ptr2[6]);

    if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT16) {
        SwigluForward<half, half> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        pk_runtime::OperatorWait(sysArgs);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT) {
        SwigluForward<float, float> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        pk_runtime::OperatorWait(sysArgs);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_BF16) {
        // #if defined(__CCE_KT_TEST__) || (__CCE_AICORE__ == 220)
        SwigluForward<bfloat16_t, bfloat16_t> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        pk_runtime::OperatorWait(sysArgs);
        op.Process(tileI, tileCnt);
        // #endif
    }
}

extern "C" __global__ __aicore__ void swiglu_forward()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    swiglu_forward_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}