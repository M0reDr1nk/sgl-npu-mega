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
#include "../op_host/moe_gating_top_k_tiling.h"
#include "moe_gating_topk.h"
using namespace AscendC;
using namespace MoeGatingTopK;

#define TILING_KEY_REGBASE 10000
#define TILING_KEY_HASH_INT32_INT64 10001
#define TILING_KEY_HASH_INT32_INT32 10002
#define TILING_KEY_HASH_INT64_INT64 10003
#define TILING_KEY_HASH_INT64_INT32 10004

extern "C" __attribute__((noinline)) __aicore__ void moe_gating_topk_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios: input/output tensor pointers
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR x = reinterpret_cast<GM_ADDR>(args_ptr[0]);
    GM_ADDR bias = reinterpret_cast<GM_ADDR>(args_ptr[1]);
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(args_ptr[2]);
    GM_ADDR y = reinterpret_cast<GM_ADDR>(args_ptr[3]);
    GM_ADDR expertIdx = reinterpret_cast<GM_ADDR>(args_ptr[4]);
    GM_ADDR out = reinterpret_cast<GM_ADDR>(args_ptr[5]);

    // args: tiling data
    __gm__ MoeGatingTopKRegbaseTilingData* params = (__gm__ MoeGatingTopKRegbaseTilingData*) args;
    MoeGatingTopKRegbaseTilingData tiling;
    tiling.needCoreNum = params->needCoreNum;
    tiling.rowCount = params->rowCount;
    tiling.perCoreRowCount = params->perCoreRowCount;
    tiling.lastCoreRowCount = params->lastCoreRowCount;
    tiling.expertCount = params->expertCount;
    tiling.addBias = params->addBias;
    tiling.k = params->k;
    tiling.kGroup = params->kGroup;
    tiling.groupCount = params->groupCount;
    tiling.perGroupExpertCount = params->perGroupExpertCount;
    tiling.perGroupExpertCountAlign = params->perGroupExpertCountAlign;
    tiling.groupSelectMode = params->groupSelectMode;
    tiling.renorm = params->renorm;
    tiling.normType = params->normType;
    tiling.outFlag = params->outFlag;
    tiling.vmsCount = params->vmsCount;
    tiling.routedScalingFactor = params->routedScalingFactor;
    tiling.eps = params->eps;
    tiling.hashFlag = params->hashFlag;

    TPipe tPipe;

    MoeGatingTopKRegbase<float> op;
    op.Init(x, bias, nullptr, nullptr, y, expertIdx, out, workspace, &tiling, &tPipe, tileIdx, tileNum);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
    
}

extern "C" __global__ __aicore__ void moe_gating_topk(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_gating_topk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
