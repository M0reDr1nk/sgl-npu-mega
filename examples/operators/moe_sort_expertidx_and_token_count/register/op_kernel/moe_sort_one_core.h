/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file moe_sort_one_core.h
 * \brief
 */
#ifndef MOE_SORT_ONE_CORE_H
#define MOE_SORT_ONE_CORE_H

#include "kernel_operator.h"
#include "moe_common.h"
#include "moe_sort_base.h"

namespace MoeSortExpertIdxAndTokenCount {
using namespace AscendC;

class MoeSortOneCore : public MoeSortBase {
public:
    __aicore__ inline MoeSortOneCore(){};
    __aicore__ inline void Init(GM_ADDR expertForSourceRow, GM_ADDR sourceRow, GM_ADDR workspace, const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe, uint16_t tileId, uint16_t numTiles);
    __aicore__ inline void Process(uint16_t tileId, uint16_t numTiles);

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void SortCompute();
    __aicore__ inline void CopyOut();

private:
    int64_t sortNum;
    int64_t tokenNum;
    int64_t topK;
};

__aicore__ inline void MoeSortOneCore::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{ static_cast<uint16_t>(1),
        static_cast<uint32_t>(this->totalLength * sizeof(int32_t)), 0, 0, 0 };
    DataCopyPadExtParams<int32_t> dataCopyPadParams{ false, 0, 0, 0 };
    DataCopyPad(inLocal[0], expertForSourceRowGm, dataCopyParams, dataCopyPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    // DataCopyPad(inLocal[this->sortNum], sourceRowGm, dataCopyParams, dataCopyPadParams);
    LocalTensor<int32_t> rowIdxLocal = inLocal[this->sortNum];
    ArithProgression<int32_t>(rowIdxLocal, 0, 1, this->sortNum);

    sortDataCopyInQueue.EnQue(inLocal);
}

__aicore__ inline void MoeSortOneCore::SortCompute()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
    LocalTensor<int32_t> expertForSourceRowLocal = inLocal[0];
    LocalTensor<float> expertForSourceRowLocalFp32;
    expertForSourceRowLocalFp32 = expertForSourceRowLocal.ReinterpretCast<float>();
    Cast(expertForSourceRowLocalFp32, expertForSourceRowLocal, RoundMode::CAST_ROUND, this->tileLength);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(expertForSourceRowLocalFp32, expertForSourceRowLocalFp32, (float)-1, this->tileLength);
    AscendC::PipeBarrier<PIPE_V>();

    int64_t duplicateNum = this->totalLength % ONE_REPEAT_SORT_NUM;
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertForSourceRowLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
    }
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer.Get<float>(GetSortLen<float>(this->sortNum));
    Concat(concatLocal, expertForSourceRowLocalFp32, tempTensor, this->sortNum / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(this->sortNum));
    LocalTensor<uint32_t> sourceRowLocal;
    sourceRowLocal = inLocal[this->sortNum].ReinterpretCast<uint32_t>();
    AscendC::Sort<float, true>(sortedLocal, concatLocal, sourceRowLocal, tempTensor, this->sortNum / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> outLocal = sortDataCopyOutQueue.AllocTensor<float>();
    LocalTensor<float> sortedExpertForSourceRowLocal = outLocal[0];
    LocalTensor<uint32_t> expandDstToSrcRowLocal;
    expandDstToSrcRowLocal = outLocal[this->sortNum].ReinterpretCast<uint32_t>();
    Extract(sortedExpertForSourceRowLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(sortedExpertForSourceRowLocal, sortedExpertForSourceRowLocal, (float)-1, this->tileLength);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> expertForSourceRowLocalInt32;
    expertForSourceRowLocalInt32 = sortedExpertForSourceRowLocal.ReinterpretCast<int32_t>();
    Cast(expertForSourceRowLocalInt32, sortedExpertForSourceRowLocal, RoundMode::CAST_ROUND, this->tileLength);
    AscendC::PipeBarrier<PIPE_V>();
    sortDataCopyOutQueue.EnQue<float>(outLocal);
    sortDataCopyInQueue.FreeTensor(inLocal);
}

__aicore__ inline void MoeSortOneCore::CopyOut()
{
    LocalTensor<int32_t> outLocal = sortDataCopyOutQueue.DeQue<int32_t>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = this->totalLength * sizeof(int32_t);
    DataCopyPad(sortedExpertForSourceRowGm, outLocal[0], intriParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    // Keep the sort permutation (destination row -> original flattened
    // token/top-k row) in the second workspace segment for init-routing's
    // gather.  Finalize-routing consumes the inverse permutation instead.
    DataCopyPad(expandDstToSrcRowGm, outLocal[this->sortNum], intriParams);
    event_t eventIdMte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIdMte3ToS);

    // Reuse the first half of outLocal after sortedExpert has been copied out.
    // Decode has only tokenNum * topK = 64 rows, so scalar UB permutation is
    // both cheaper and safer than introducing a SIMT phase into this kernel.
    for (int32_t dst = 0; dst < static_cast<int32_t>(this->totalLength); ++dst) {
        int32_t srcTokenMajor = outLocal.GetValue(this->sortNum + dst);
        int32_t token = srcTokenMajor / static_cast<int32_t>(this->topK);
        int32_t k = srcTokenMajor % static_cast<int32_t>(this->topK);
        // Finalize-routing dropPadMode=0 addresses row maps in K-major order.
        int32_t srcKMajor = k * static_cast<int32_t>(this->tokenNum) + token;
        outLocal.SetValue(srcKMajor, dst);
    }

    event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIdSToMte3);
    WaitFlag<HardEvent::S_MTE3>(eventIdSToMte3);
    DataCopyPad(sourceRowGm, outLocal[0], intriParams);
    AscendC::PipeBarrier<PIPE_ALL>();

    sortDataCopyOutQueue.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortOneCore::Init(GM_ADDR expertForSourceRow, GM_ADDR sourceRow, GM_ADDR workspace, const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe, uint16_t tileId, uint16_t numTiles)
{
    this->tileLength = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum = Ceil(this->tileLength, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->totalLength = tilingData->n * tilingData->k;
    this->tokenNum = tilingData->n;
    this->topK = tilingData->k;
    this->coreNum = tilingData->coreNum;
    this->pipe = tPipe;

    expertForSourceRowGm.SetGlobalBuffer((__gm__ int32_t *)expertForSourceRow, this->tileLength);
    sourceRowGm.SetGlobalBuffer((__gm__ int32_t *)sourceRow, this->tileLength);
    sortedExpertForSourceRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace), this->tileLength);
    expandDstToSrcRowGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t *>(workspace) + Align(this->totalLength, sizeof(int32_t)),
        this->tileLength);

    if (tileId == 0) {
        expertCountTempGm.SetGlobalBuffer((__gm__ int32_t *)workspace +
                                              Align(tilingData->n * tilingData->k, sizeof(int32_t)) * 2,
                                          tilingData->actualExpertNum);
        InitGlobalMemory(expertCountTempGm, tilingData->actualExpertNum, 0);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    }
    // int64_t coreNum = GetBlockNum();

    // key and value
    int64_t kvFactor = 2;
    int64_t buffSize = this->sortNum * sizeof(int32_t) * kvFactor;
    pipe->InitBuffer(sortDataCopyInQueue, bufferNum, buffSize);
    pipe->InitBuffer(sortDataCopyOutQueue, bufferNum, buffSize);
    pipe->InitBuffer(tempBuffer, buffSize);
    pipe->InitBuffer(sortedBuffer, buffSize);
}

__aicore__ inline void MoeSortOneCore::Process(uint16_t tileId, uint16_t numTiles)
{
    (void)numTiles;
    if (tileId < 1) {
        CopyIn();
        SortCompute();
        CopyOut();
    }
    // this->SyncAll();
}
} // namespace MoeSortExpertIdxAndTokenCount
#endif // MOE_SORT_ONE_CORE_H
