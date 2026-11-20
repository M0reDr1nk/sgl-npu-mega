/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_v3_expert_tokens_count.h
 * \brief
 */
#ifndef MOE_V3_EXPERT_TOKENS_COUNT_H_REGBASE
#define MOE_V3_EXPERT_TOKENS_COUNT_H_REGBASE

#include "moe_common.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace MoeSortExpertIdxAndTokenCount {
using namespace AscendC;

constexpr int64_t CUMSUM_MODE = 0LL;
constexpr int64_t COUNT_MODE = 1LL;
constexpr int64_t KEY_VALUE_MODE = 2LL;
constexpr int64_t KEY_VALUE_MODE_DIM_NUM = 2LL;

class MoeExpertTokensCount {
public:
    __aicore__ inline MoeExpertTokensCount(){};
    __aicore__ inline void Init(GM_ADDR expertTokensCount, GM_ADDR activeExperts, GM_ADDR workspace,
                                const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe);
    __aicore__ inline void Process(uint16_t tileIdx, uint16_t tileNum);

private:
    __aicore__ inline void CopyOut();

    __aicore__ inline void expertCountCopyIn();
    __aicore__ inline void expertCountCompute();
    __aicore__ inline void expertCountCopyOut();
    __aicore__ inline void InitBasicParams(const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe);

private:
    GlobalTensor<int32_t> sortedExpertIdxGm_;
    GlobalTensor<int64_t> expertTokensCountGm_;
    GlobalTensor<int32_t> activeExpertsGm_;
    GlobalTensor<int32_t> expertTotalCountGm_;
    GlobalTensor<int32_t> expertIdxValueGm_;
    TPipe *pipe_;

    // TQue<QuePosition::VECIN, 1> sortedExpertIdxInQueue_;
    TQue<QuePosition::VECOUT, 1> expertIdxCountOutQueue_;
    TQue<QuePosition::VECOUT, 1> expertTotalCountQueue_;
    TQue<QuePosition::VECOUT, 1> activeExpertsOutQueue_;

    const MoeExpertTokensCountTilingData *expertTokensCountTilingData_;
    int64_t blockIdx_;
    int64_t needCoreNum_;
    int64_t perCoreElements_;
    int64_t curCoreElements_ = 0;
    int64_t expertStart_ = 0;
    int64_t expertEnd_ = 0;
    int64_t actualExpertNum_ = 0;
    int64_t coreLoopsNum_ = 0;
    int64_t perCorePerLoopElements_ = 0;
    int64_t perCoreLastLoopElements_ = 0;
    int64_t actualExpertTotalNum_ = 0;
    int64_t expertNum_ = 0;
    int64_t expertTokensNumType_ = 0;
    int64_t expertCountElements_ = 0;
    int64_t coreNum_ = 0;
    int64_t dropPadMode_ = 0;
    int64_t needExpertTotalCount_ = 0;
    int32_t finalExpertId_ = -1;
    int32_t expertTokenValue_ = 0;
};

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void ComputeExpertFirstIndexSimt(
    int32_t elementNum, int32_t expertStart, int32_t expertEnd, __gm__ int32_t *sortedExpertIdGmAddr,
    __local_mem__ int32_t *expertFirstIndexLocalAddr)
{
    for (auto i = static_cast<int32_t>(threadIdx.x); i < elementNum;
         i += static_cast<int32_t>(blockDim.x)) {
        auto currExpertId = sortedExpertIdGmAddr[i];
        if (currExpertId >= expertEnd) {
            break;
        }
        auto prevExpertId = (i == 0 ? -1 : sortedExpertIdGmAddr[i - 1]);
        if (currExpertId != prevExpertId) {
            expertFirstIndexLocalAddr[currExpertId - expertStart] = i;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void ComputeExpertCountOutSimt(
    int32_t elementNum, int32_t expertStart, int32_t expertEnd, __gm__ int32_t *sortedExpertIdGmAddr,
    __local_mem__ int32_t *expertFirstIndexLocalAddr, __local_mem__ int32_t *expertCountOutLocalAddr)
{
    for (auto i = static_cast<int32_t>(threadIdx.x); i < elementNum;
         i += static_cast<int32_t>(blockDim.x)) {
        auto currExpertId = sortedExpertIdGmAddr[i];
        if (currExpertId >= expertEnd) {
            break;
        }
        if (i == elementNum - 1 || currExpertId != sortedExpertIdGmAddr[i + 1]) {
            expertCountOutLocalAddr[currExpertId - expertStart] =
                i + 1 - expertFirstIndexLocalAddr[currExpertId - expertStart];
        }
    }
}

__aicore__ inline void MoeExpertTokensCount::InitBasicParams(const MoeSortExpertIdxAndTokenCountTilingData *tilingData,
                                                          TPipe *tPipe)
{
    pipe_ = tPipe;
    expertTokensCountTilingData_ = &(tilingData->expertTokensCountParamsOp);
    // blockIdx_ = tileIdx;
    needCoreNum_ = expertTokensCountTilingData_->needCoreNum;
    perCoreElements_ = expertTokensCountTilingData_->perCoreElements;
    expertStart_ = tilingData->expertStart;
    expertEnd_ = tilingData->expertEnd;
    actualExpertNum_ = tilingData->actualExpertNum;
    expertNum_ = tilingData->expertNum;
    expertTokensNumType_ = tilingData->expertTokensNumType;
    coreNum_ = tilingData->coreNum;
    dropPadMode_ = tilingData->dropPadMode;

    int64_t totalElements = tilingData->n * tilingData->k;
    curCoreElements_ = totalElements; // 0号核处理全部元素
    perCoreElements_ = totalElements;
    coreLoopsNum_ = 1; // 单次循环处理全部数据
    perCorePerLoopElements_ = totalElements;
    perCoreLastLoopElements_ = totalElements;
 
    expertCountElements_ = actualExpertNum_;
}

__aicore__ inline void MoeExpertTokensCount::Init(GM_ADDR expertTokensCount, GM_ADDR activeExperts, GM_ADDR workspace, const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe)
{
    InitBasicParams(tilingData, tPipe);
    // int64_t sortUsedLength = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t)) * NUM_TWO;
    sortedExpertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)workspace);

    expertTokensCountGm_.SetGlobalBuffer((__gm__ int64_t *)expertTokensCount);
    activeExpertsGm_.SetGlobalBuffer((__gm__ int32_t *)activeExperts);
    expertTotalCountGm_.SetGlobalBuffer((__gm__ int32_t *)workspace +
                                            Align(tilingData->n * tilingData->k, sizeof(int32_t)) * 2 +
                                            Align(actualExpertNum_, sizeof(int32_t)));
    int64_t sortedExpertIdxInLen = Max(perCorePerLoopElements_, perCoreLastLoopElements_);
    pipe_->InitBuffer(expertIdxCountOutQueue_, 1, 256 * sizeof(int64_t));
    // pipe_->InitBuffer(sortedExpertIdxInQueue_, 1, AlignBytes(sortedExpertIdxInLen, sizeof(int32_t)));
    pipe_->InitBuffer(expertTotalCountQueue_, 1, AlignBytes(1, sizeof(int32_t)));
    pipe_->InitBuffer(activeExpertsOutQueue_, 1, AlignBytes(257, sizeof(int32_t)));
}

__aicore__ inline void MoeExpertTokensCount::Process(uint16_t tileIdx, uint16_t tileNum)
{
    if (tileIdx == 0) {

        LocalTensor<int64_t> expertCountOutLocal = expertIdxCountOutQueue_.AllocTensor<int64_t>();
        for (int64_t i = 0; i < curCoreElements_; i++) {
            int64_t currExpertId = static_cast<int64_t>(sortedExpertIdxGm_.GetValue(i));
            if (currExpertId >= expertEnd_) {
                break;
            }
            if (currExpertId >= expertStart_) {
                int64_t localIdx = currExpertId - expertStart_;
                expertCountOutLocal.SetValue(localIdx, static_cast<int64_t>(expertCountOutLocal.GetValue(localIdx) + 1));
            }
        }

        LocalTensor<int32_t> expertTotalCountLocal = expertTotalCountQueue_.AllocTensor<int32_t>();
        expertTotalCountLocal.SetValue(0, static_cast<int32_t>(curCoreElements_));

        LocalTensor<int32_t> activeExpertsLocal = activeExpertsOutQueue_.AllocTensor<int32_t>();
        int32_t activeCount = 0;
        int64_t cumulativeCount = 0;
        for (int64_t expert = 0; expert < expertCountElements_; ++expert) {
            const int64_t expertCount = expertCountOutLocal.GetValue(expert);
            if (expertCount > 0) {
                activeExpertsLocal.SetValue(++activeCount, static_cast<int32_t>(expert));
            }
            cumulativeCount += expertCount;
            expertCountOutLocal.SetValue(expert, cumulativeCount);
        }
        activeExpertsLocal.SetValue(0, activeCount);

        AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(1),
            static_cast<uint32_t>(expertCountElements_ * sizeof(int64_t)), 0, 0, 0};

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(expertTokensCountGm_, expertCountOutLocal, copyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        copyParams.blockLen = static_cast<uint32_t>((activeCount + 1) * sizeof(int32_t));
        AscendC::DataCopyPad(activeExpertsGm_, activeExpertsLocal, copyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        activeExpertsOutQueue_.FreeTensor(activeExpertsLocal);
        expertIdxCountOutQueue_.FreeTensor(expertCountOutLocal);

        copyParams.blockLen = sizeof(int32_t);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(expertTotalCountGm_, expertTotalCountLocal, copyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        expertTotalCountQueue_.FreeTensor(expertTotalCountLocal);
    }

}
} // namespace MoeSortExpertIdxAndTokenCount
#endif // MOE_V3_EXPERT_TOKENS_COUNT_H_REGBASE
