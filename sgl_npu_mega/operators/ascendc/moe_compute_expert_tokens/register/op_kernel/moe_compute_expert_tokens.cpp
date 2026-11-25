/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_compute_expert_tokens.cpp
 * \brief
 */
#include "pk_kernel_args.h"
#include "moe_compute_expert_tokens_int32_l.h"
#include "moe_compute_expert_tokens_int32_ss.h"
#include "moe_compute_expert_tokens_int32_m.h"

using namespace MoeCompute;

inline __aicore__ void InitTilingData(const __gm__ MoeComputeExpertTokensTilingData *p_tilingdata,
MoeComputeExpertTokensTilingData &tilingdata)
{
    tilingdata.totalCoreNum = p_tilingdata->totalCoreNum;
    tilingdata.usedCoreNumBefore = p_tilingdata->usedCoreNumBefore;
    tilingdata.usedCoreNumBefore3 = p_tilingdata->usedCoreNumBefore3;
    tilingdata.usedCoreNumAfter = p_tilingdata->usedCoreNumAfter;
    tilingdata.ubSize = p_tilingdata->ubSize;
    tilingdata.workLocalNeedSize = p_tilingdata->workLocalNeedSize;
    tilingdata.sortedExpertNum = p_tilingdata->sortedExpertNum;
    tilingdata.normalCoreHandleNumAfter = p_tilingdata->normalCoreHandleNumAfter;
    tilingdata.normalCoreLoopNumAfter = p_tilingdata->normalCoreLoopNumAfter;
    tilingdata.normalCoreHandleNumPerLoopAfter = p_tilingdata->normalCoreHandleNumPerLoopAfter;
    tilingdata.normalCoreHandleNumTailLoopAfter = p_tilingdata->normalCoreHandleNumTailLoopAfter;
    tilingdata.tailCoreHandleNumAfter = p_tilingdata->tailCoreHandleNumAfter;
    tilingdata.tailCoreLoopNumAfter = p_tilingdata->tailCoreLoopNumAfter;
    tilingdata.tailCoreHandleNumPerLoopAfter = p_tilingdata->tailCoreHandleNumPerLoopAfter;
    tilingdata.tailCoreHandleNumTailLoopAfter = p_tilingdata->tailCoreHandleNumTailLoopAfter;
    tilingdata.numOfExpert = p_tilingdata->numOfExpert;
    tilingdata.normalCoreHandleNumBefore = p_tilingdata->normalCoreHandleNumBefore;
    tilingdata.normalCoreLoopNumBefore = p_tilingdata->normalCoreLoopNumBefore;
    tilingdata.normalCoreHandleNumPerLoopBefore = p_tilingdata->normalCoreHandleNumPerLoopBefore;
    tilingdata.normalCoreHandleNumTailLoopBefore = p_tilingdata->normalCoreHandleNumTailLoopBefore;
    tilingdata.tailCoreHandleNumBefore = p_tilingdata->tailCoreHandleNumBefore;
    tilingdata.tailCoreLoopNumBefore = p_tilingdata->tailCoreLoopNumBefore;
    tilingdata.tailCoreHandleNumPerLoopBefore = p_tilingdata->tailCoreHandleNumPerLoopBefore;
    tilingdata.tailCoreHandleNumTailLoopBefore = p_tilingdata->tailCoreHandleNumTailLoopBefore;
    tilingdata.handleNumPerCoreBefore = p_tilingdata->handleNumPerCoreBefore;
    tilingdata.handleNumTailCoreBefore = p_tilingdata->handleNumTailCoreBefore;
    tilingdata.loopCountBefore = p_tilingdata->loopCountBefore;
    tilingdata.loopCountTailBefore = p_tilingdata->loopCountTailBefore;
    tilingdata.handleNumPerLoopBefore = p_tilingdata->handleNumPerLoopBefore;
    tilingdata.handleNumTailCorePerLoopBefore = p_tilingdata->handleNumTailCorePerLoopBefore;
    tilingdata.handleExpertNumLoopCount = p_tilingdata->handleExpertNumLoopCount;
    tilingdata.handleExpertNumMainCorePerLoop = p_tilingdata->handleExpertNumMainCorePerLoop;
    tilingdata.handleExpertNumTailCorePerLoop = p_tilingdata->handleExpertNumTailCorePerLoop;
    tilingdata.loopCountTailCoreMainLoop = p_tilingdata->loopCountTailCoreMainLoop;
    tilingdata.handleNumTailCoreMainLoop = p_tilingdata->handleNumTailCoreMainLoop;
    tilingdata.loopCountTailCoreTailLoop = p_tilingdata->loopCountTailCoreTailLoop;
    tilingdata.handleNumTailCoreTailLoop = p_tilingdata->handleNumTailCoreTailLoop;
    tilingdata.userWorkspaceSize = p_tilingdata->userWorkspaceSize;
    tilingdata.tilingKey = p_tilingdata->tilingKey;
}

extern "C" __attribute__((noinline)) __aicore__ void moe_compute_expert_tokens_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);
    GM_ADDR sortExperts = A;
    GM_ADDR out = B;
    GM_ADDR userWS = C;
    if (userWS == nullptr) {
        return;
    }
    MoeComputeExpertTokensTilingData tilingData;
    InitTilingData((const __gm__ MoeComputeExpertTokensTilingData *)args, tilingData);

    if (tilingData.tilingKey == (1001)) {
        MoeCompute::MoeComputeExpertTokensInt32SS<int32_t> op;
        op.Init(sortExperts, out, userWS, &tilingData, tileIdx, tileNum);
        op.Process(tileIdx, tileNum);
    } else if (tilingData.tilingKey == (1002)) {
        MoeCompute::MoeComputeExpertTokensInt32M<int32_t> op;
        op.Init(sortExperts, out, userWS, &tilingData, tileIdx, tileNum);
        op.Process(tileIdx, tileNum);
    } else if (tilingData.tilingKey == (1003)) {
        MoeCompute::MoeComputeExpertTokensInt32L<int32_t> op;
        op.Init(sortExperts, out, userWS, &tilingData, tileIdx, tileNum);
        op.Process(tileIdx, tileNum);
    }
}

extern "C" __global__ __aicore__ void moe_compute_expert_tokens(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_compute_expert_tokens_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}