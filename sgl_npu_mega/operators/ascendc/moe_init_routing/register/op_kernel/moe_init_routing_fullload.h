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
 * \file moe_init_routing_fullload.h
 * \brief
 */
#ifndef MOE_FULL_LOAD_H
#define MOE_FULL_LOAD_H

#include "moe_mrgsort.h"
#include "moe_sort_base.h"

namespace MoeInitRouting {
using namespace AscendC;

constexpr int32_t BLOCK_B32_SIZE = 8;
constexpr int32_t REPEAT_B32_SIZE = 64;
constexpr int32_t CONSTANT_TWO = 2;
constexpr int32_t CONSTANT_THREE = 3;
constexpr int32_t CONSTANT_FOUR = 4;
constexpr int32_t CONSTANT_FIVE = 5;
constexpr int32_t CONSTANT_SIX = 6;
constexpr int32_t CONSTANT_SEVEN = 7;

template <typename T> class MoeFullLoad : public MoeSortBase {
public:
    __aicore__ inline MoeFullLoad(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR rowIdx, GM_ADDR expertIdx, GM_ADDR expandedX, GM_ADDR expandedRowIdx,
        GM_ADDR expandedExpertIdx, GM_ADDR workspace, const MoeInitRoutingTilingData *tilingData, TPipe *tPipe, 
        uint16_t tileId, uint16_t numTiles);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void SortCompute();
    __aicore__ inline void CopyOutIdx();
    __aicore__ inline void CopyOutEmpty();
    __aicore__ inline void CopyOutX();
    __aicore__ inline void ArithProgressionPerf(const LocalTensor<int32_t> &dst, const int32_t firstValue,
        const int32_t diffValue, int32_t countAlign);

private:
    int64_t sortNum_;
    const GatherOutComputeTilingData *gatherOutTilingData_;
    int64_t blockIdx_;
    int64_t needCoreNum_;
    int64_t coreRows_;
    int64_t perCoreRows_;
    int64_t k_;
    int64_t n_;
    int64_t cols_;
    int64_t activateRows_;
    int64_t coreK_;
    int64_t perCoreK_;
    int64_t splitFlag_;

    TQue<QuePosition::VECIN, 1> xCopyInQueue_;
    TQue<QuePosition::VECOUT, 1> expandedRowIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandedExpertIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandDstToSrcRowQueue_;

    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> rowIdxGm_;
    GlobalTensor<int32_t> expertIdxGm_;

    GlobalTensor<T> expandedXGm_;
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<int32_t> expandedExpertIdxGm_;
};

template <typename T>
__aicore__ inline void MoeFullLoad<T>::ArithProgressionPerf(const LocalTensor<int32_t> &dst, const int32_t firstValue,
    const int32_t diffValue, int32_t countAlign)
{
    // countAlign must be eight aligned
    countAlign = (countAlign + CONSTANT_SEVEN) / BLOCK_B32_SIZE * BLOCK_B32_SIZE;
    dst.SetValue(0, firstValue);
    dst.SetValue(1, firstValue + diffValue * 1);
    dst.SetValue(CONSTANT_TWO, firstValue + diffValue * CONSTANT_TWO);
    dst.SetValue(CONSTANT_THREE, firstValue + diffValue * CONSTANT_THREE);
    dst.SetValue(CONSTANT_FOUR, firstValue + diffValue * CONSTANT_FOUR);
    dst.SetValue(CONSTANT_FIVE, firstValue + diffValue * CONSTANT_FIVE);
    dst.SetValue(CONSTANT_SIX, firstValue + diffValue * CONSTANT_SIX);
    dst.SetValue(CONSTANT_SEVEN, firstValue + diffValue * CONSTANT_SEVEN);
    auto eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventID);
    WaitFlag<HardEvent::S_V>(eventID);
    if (countAlign > BLOCK_B32_SIZE) {
        int32_t offset;
        if (countAlign > REPEAT_B32_SIZE) {
            for (int32_t i = 1; i < BLOCK_B32_SIZE; i++) {
                offset = i * BLOCK_B32_SIZE;
                Adds(dst[offset], dst, diffValue * offset, BLOCK_B32_SIZE, 1, { 1, 1, 1, 1 });
                AscendC::PipeBarrier<PIPE_V>();
            }
            int32_t loopTimes = (countAlign + REPEAT_B32_SIZE - 1) / REPEAT_B32_SIZE;
            for (int32_t i = 1; i < loopTimes - 1; i++) {
                offset = i * REPEAT_B32_SIZE;
                Adds(dst[offset], dst, diffValue * offset, REPEAT_B32_SIZE, 1, { 1, 1, 1, 1 });
                AscendC::PipeBarrier<PIPE_V>();
            }
            offset = (loopTimes - 1) * REPEAT_B32_SIZE;
            Adds(dst[offset], dst, diffValue * offset, countAlign - offset, 1, { 1, 1, 1, 1 });
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            for (int32_t i = 1; i < countAlign / BLOCK_B32_SIZE; i++) {
                offset = i * BLOCK_B32_SIZE;
                Adds(dst[offset], dst, diffValue * offset, BLOCK_B32_SIZE, 1, { 1, 1, 1, 1 });
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::CopyIn()
{
    LocalTensor<T> xLocal = xCopyInQueue_.AllocTensor<T>();
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{ static_cast<uint16_t>(1),
        static_cast<uint32_t>(this->totalLength * sizeof(int32_t)), 0, 0, 0 };
    DataCopyPadExtParams<int32_t> dataCopyPadParams{ false, 0, 0, 0 };
    DataCopyPad(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    DataCopyPad(inLocal[this->sortNum_], rowIdxGm_, dataCopyParams, dataCopyPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();

    DataCopyExtParams dataXCopyParams{ static_cast<uint16_t>(this->coreRows_),
        static_cast<uint32_t>(this->cols_ * sizeof(T)), 0, 0, 0 };
    DataCopyPadExtParams<T> dataXCopyPadParams{ false, 0, 0, static_cast<T>(0) };
    int64_t outIndex = 0;
    if (this->splitFlag_ == SPLIT_N) {
        outIndex = this->blockIdx_ * this->perCoreRows_ * this->cols_;
    }
    DataCopyPad(xLocal, xGm_[outIndex], dataXCopyParams, dataXCopyPadParams);
    xCopyInQueue_.EnQue(xLocal);
    sortDataCopyInQueue.EnQue(inLocal);
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::SortCompute()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdxLocal = inLocal[0];
    LocalTensor<uint32_t> rowIdxLocal = inLocal[this->sortNum_].template ReinterpretCast<uint32_t>();
    LocalTensor<float> expertIdxLocalFp32 = expertIdxLocal.ReinterpretCast<float>();
    Cast(expertIdxLocalFp32, expertIdxLocal, RoundMode::CAST_ROUND, this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(expertIdxLocalFp32, expertIdxLocalFp32, (float)-1, this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    int64_t duplicateNum = this->totalLength % ONE_REPEAT_SORT_NUM;
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertIdxLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
    }
    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer.Get<float>(GetSortLen<float>(this->sortNum_));
    Concat(concatLocal, expertIdxLocalFp32, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(this->sortNum_));
    Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<float> expandedExpertIdxLocal = expandedExpertIdxCopyOutQueue_.AllocTensor<float>();
    LocalTensor<uint32_t> expandDstToSrcRowLocal = expandDstToSrcRowQueue_.AllocTensor<uint32_t>();
    LocalTensor<float> expandDstToSrcRowLocalFp32 = expandDstToSrcRowLocal.ReinterpretCast<float>();
    Extract(expandedExpertIdxLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(expandDstToSrcRowLocalFp32, expandDstToSrcRowLocal.ReinterpretCast<int32_t>(), RoundMode::CAST_ROUND,
        this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(expandedExpertIdxLocal, expandedExpertIdxLocal, (float)-1, this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<int32_t> expandedExpertIdxLocalInt32;
    expandedExpertIdxLocalInt32 = expandedExpertIdxLocal.ReinterpretCast<int32_t>();
    Cast(expandedExpertIdxLocalInt32, expandedExpertIdxLocal, RoundMode::CAST_ROUND, this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdxLocalInt32);

    LocalTensor<uint32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.AllocTensor<uint32_t>();
    LocalTensor<uint32_t> expandedRowIdxU32 = expandedRowIdx.ReinterpretCast<uint32_t>();
    Muls(expandDstToSrcRowLocalFp32, expandDstToSrcRowLocalFp32, (float)-1, this->totalLength);
    AscendC::PipeBarrier<PIPE_V>();
    ArithProgressionPerf(inLocal[this->sortNum_], 0, 1, this->totalLength);
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expandDstToSrcRowLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
    }
    Concat(concatLocal, expandDstToSrcRowLocalFp32, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    Extract(tempTensor, expandedRowIdxU32, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
    expandedRowIdxCopyOutQueue_.EnQue<uint32_t>(expandedRowIdx);
    sortDataCopyInQueue.FreeTensor(inLocal);

    expandDstToSrcRowQueue_.FreeTensor(expandDstToSrcRowLocal);
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::CopyOutIdx()
{
    LocalTensor<int32_t> expandedExpertIdx = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.DeQue<int32_t>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = this->totalLength * sizeof(int32_t);
    DataCopyPad(expandedExpertIdxGm_, expandedExpertIdx, intriParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    DataCopyPad(expandedRowIdxGm_, expandedRowIdx, intriParams);
    expandedExpertIdxCopyOutQueue_.FreeTensor(expandedExpertIdx);
    expandedRowIdxCopyOutQueue_.EnQue(expandedRowIdx);
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::CopyOutX()
{
    LocalTensor<int32_t> expendRowIdx = expandedRowIdxCopyOutQueue_.DeQue<int32_t>();
    LocalTensor<T> x = xCopyInQueue_.DeQue<T>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = this->cols_ * sizeof(T);
    int64_t inFactor = Align(this->cols_, sizeof(T));
    int64_t idxStart;
    if (this->splitFlag_ == SPLIT_N) {
        idxStart = this->blockIdx_ * this->perCoreRows_;
    } else {
        idxStart = this->blockIdx_ * this->perCoreRows_ * this->perCoreK_;
    }
    int outIndex;
    for (int64_t i = 0; i < this->coreRows_; i++) {
        for (int64_t k = 0; k < this->coreK_; k++) {
            outIndex = expendRowIdx.GetValue(idxStart + this->n_ * k + i);
            if (outIndex < this->activateRows_) {
                event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(eventIdSToMte3);
                WaitFlag<HardEvent::S_MTE3>(eventIdSToMte3);
                DataCopyPad(expandedXGm_[outIndex * this->cols_], x[i * inFactor], intriParams);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    expandedRowIdxCopyOutQueue_.FreeTensor(expendRowIdx);
    xCopyInQueue_.FreeTensor(x);
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::CopyOutEmpty()
{
    LocalTensor<int32_t> outLocal = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
    expandedExpertIdxCopyOutQueue_.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void MoeFullLoad<T>::Init(GM_ADDR x, GM_ADDR rowIdx, GM_ADDR expertIdx, GM_ADDR expandedX,
    GM_ADDR expandedRowIdx, GM_ADDR expandedExpertIdx, GM_ADDR workspace, const MoeInitRoutingTilingData *tilingData,
    TPipe *tPipe, uint16_t tileId, uint16_t numTiles)
{
    this->gatherOutTilingData_ = &(tilingData->gatherOutComputeParamsOp);
    this->blockIdx_ = tileId;
    splitFlag_ = gatherOutTilingData_->splitFlag;
    this->k_ = tilingData->k;
    this->n_ = tilingData->n;
    this->cols_ = tilingData->cols;
    this->needCoreNum_ = this->gatherOutTilingData_->needCoreNum;
    this->perCoreRows_ = this->gatherOutTilingData_->perCoreRows;
    this->perCoreK_ = this->gatherOutTilingData_->perCoreK;
    this->activateRows_ = this->gatherOutTilingData_->activateRows;
    if (this->blockIdx_ == this->gatherOutTilingData_->needCoreNum - 1) {
        this->coreRows_ = this->gatherOutTilingData_->lastCoreRows;
        this->coreK_ = this->gatherOutTilingData_->lastCoreK;
    } else {
        this->coreRows_ = this->gatherOutTilingData_->perCoreRows;
        this->coreK_ = this->gatherOutTilingData_->perCoreK;
    }


    this->tileLength = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum_ = Ceil(this->tileLength, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->totalLength = tilingData->n * tilingData->k;
    this->pipe = tPipe;

    xGm_.SetGlobalBuffer((__gm__ T *)x);
    rowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)rowIdx, this->tileLength);
    expertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expertIdx, this->tileLength);

    expandedXGm_.SetGlobalBuffer((__gm__ T *)expandedX);
    expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx, this->tileLength);
    expandedExpertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedExpertIdx, this->tileLength);

    int64_t kvFactor = 2;
    int64_t buffSize = this->sortNum_ * sizeof(int32_t);

    pipe->InitBuffer(xCopyInQueue_, 1, AlignBytes(this->cols_, sizeof(T)) * this->coreRows_);
    pipe->InitBuffer(expandedRowIdxCopyOutQueue_, bufferNum, buffSize);
    pipe->InitBuffer(expandedExpertIdxCopyOutQueue_, bufferNum, buffSize);
    pipe->InitBuffer(expandDstToSrcRowQueue_, bufferNum, buffSize);
    pipe->InitBuffer(sortDataCopyInQueue, bufferNum, buffSize * kvFactor);
    pipe->InitBuffer(tempBuffer, buffSize * kvFactor);
    pipe->InitBuffer(sortedBuffer, buffSize * kvFactor);
}

template <typename T> __aicore__ inline void MoeFullLoad<T>::Process()
{
    if (this->totalLength <= 0) {
        return;
    }
    if (this->blockIdx_ == 0) {
        CopyIn();
        SortCompute();
        CopyOutIdx();
        CopyOutX();
    } else if (this->blockIdx_ < this->needCoreNum_) {
        CopyIn();
        SortCompute();
        CopyOutEmpty();
        CopyOutX();
    }
}
} // namespace MoeInitRouting
#endif // MOE_FULL_LOAD_H