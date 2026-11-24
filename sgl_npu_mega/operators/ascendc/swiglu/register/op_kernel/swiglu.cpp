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
#include "swiglu.h"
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
    //AscendC::printf("indata %p, glist %p, outData %p\n", inData, groupList, outData);

    TileOps::SwiGluForwardTilingData tiling;
    __gm__ TileOps::SwiGluForwardTilingData* args_ptr2 = (__gm__ TileOps::SwiGluForwardTilingData*)args;
    tiling.rowLen = args_ptr2->rowLen;
    tiling.colLen = args_ptr2->colLen;
    tiling.rowLenPerTile = args_ptr2->rowLenPerTile;
    tiling.colLenPerTile = args_ptr2->colLenPerTile;
    tiling.tileNumPerLine = args_ptr2->tileNumPerLine;
    tiling.basicRowLen = args_ptr2->basicRowLen;
    tiling.basicColLen = args_ptr2->basicColLen;
    tiling.dataType = args_ptr2->dataType;
    //AscendC::printf("tiling.info %d, %d, %d, %d, %d, %d, %d, %d\n", tiling.rowLen, tiling.colLen, tiling.rowLenPerTile, tiling.colLenPerTile,
        // tiling.tileNumPerLine, tiling.basicRowLen, tiling.basicColLen, tiling.dataType);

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
        //AscendC::printf("SwigluForward\n");
        SwigluForward<bfloat16_t, bfloat16_t> op;
        //AscendC::printf("Init\n");
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        //AscendC::printf("Processfdfd\n");
        pk_runtime::OperatorWait(sysArgs);
        op.Process(tileI, tileCnt);
        //AscendC::printf("Process done\n");
        // #endif
    }
}

extern "C" __global__ __aicore__ void swiglu_forward()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    swiglu_forward_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}