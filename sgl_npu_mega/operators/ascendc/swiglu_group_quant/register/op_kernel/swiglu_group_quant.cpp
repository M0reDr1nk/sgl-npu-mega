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
#include "swiglu_mx_quant_perf.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void swiglu_group_quant_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios: input/output tensor pointers
    // Input order: x, groupList, expert_depend
    // Output order: y, yScale, yOrigin, expert
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = reinterpret_cast<GM_ADDR>(args_ptr[0]);
    GM_ADDR groupList = reinterpret_cast<GM_ADDR>(args_ptr[1]);
    // expert_depend (args_ptr[2]) is unused at device side — used only for tile-graph dependencies
    GM_ADDR y = reinterpret_cast<GM_ADDR>(args_ptr[3]);
    GM_ADDR yScale = reinterpret_cast<GM_ADDR>(args_ptr[4]);
    GM_ADDR yOrigin = reinterpret_cast<GM_ADDR>(args_ptr[5]);

    // args: tiling data
    __gm__ SwigluGroupQuantTilingData* params = (__gm__ SwigluGroupQuantTilingData*) args;
    SwigluGroupQuantTilingData tiling;
    tiling.bs = params->bs;
    tiling.d = params->d;
    tiling.splitD = params->splitD;
    tiling.scaleCol = params->scaleCol;
    tiling.rowOfFormerBlock = params->rowOfFormerBlock;
    tiling.rowOfTailBlock = params->rowOfTailBlock;
    tiling.rowLoopOfFormerBlock = params->rowLoopOfFormerBlock;
    tiling.rowLoopOfTailBlock = params->rowLoopOfTailBlock;
    tiling.rowFactor = params->rowFactor;
    tiling.tailRowFactorOfFormerBlock = params->tailRowFactorOfFormerBlock;
    tiling.tailRowFactorOfTailBlock = params->tailRowFactorOfTailBlock;
    tiling.dLoop = params->dLoop;
    tiling.dFactor = params->dFactor;
    tiling.tailDFactor = params->tailDFactor;
    tiling.roundScale = params->roundScale;
    tiling.outputOrigin = params->outputOrigin;
    tiling.clampLimit = params->clampLimit;
    tiling.hasClampLimit = params->hasClampLimit;
    tiling.g = params->g;
    tiling.ubSize = params->ubSize;
    tiling.gLoop = params->gLoop;
    tiling.gFactor = params->gFactor;
    tiling.tailGFactor = params->tailGFactor;
    tiling.coreNum = params->coreNum;
    tiling.expertTileCount = params->expertTileCount;

    TPipe tPipe;
    
    // yOrigin is part of the registered four-output ABI and is consumed by
    // GLM-5.2 accuracy alignment. Instantiate the path that writes it.
    SwigluGroupQuant::SwigluMxQuantPerf<bfloat16_t, FP8E4M3, FP8E8M0, true> op;
    op.Init(x, nullptr, groupList, y, yScale, yOrigin, &tiling, &tPipe, tileIdx, tileNum);
    pk_runtime::OperatorWait(sysArgs);
    op.Process(tileIdx, tileNum);
}

extern "C" __global__ __aicore__ void swiglu_group_quant(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    swiglu_group_quant_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
