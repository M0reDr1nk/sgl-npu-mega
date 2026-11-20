/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

/*!
 * \file gather_v2_simd.h
 * \brief
 */
#ifndef GATHER_V2_SIMD_H
#define GATHER_V2_SIMD_H

#include "kernel_operator.h"
#include "../op_host/tiling_data.h"

namespace gatherv2 {
using namespace AscendC;

constexpr int32_t BUFFER_NUM_SIMD = 2;

template <typename INDICES_T>
class Gatherv2Simd {
public:
    __aicore__ inline Gatherv2Simd(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR axis, GM_ADDR y,
                                TileOps::GatherV2TilingData *tilingData);
    __aicore__ inline void Process(uint16_t i, uint16_t j);
    template <typename T>
    __aicore__ inline void CopyIn(LocalTensor<T> xLocal, GlobalTensor<T> xGm, int64_t offset, uint32_t nBurst,
                                  uint32_t copyLen);
    __aicore__ inline INDICES_T GetIndex(int64_t idx, int64_t endIdx);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen);
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);

private:
    GlobalTensor<int8_t> xGm_;
    GlobalTensor<INDICES_T> indicesGm_;
    GlobalTensor<int8_t> yGm_;
    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM_SIMD> inQueue_;
    TBuf<QuePosition::VECCALC> indexBuf_;
    TileOps::GatherV2TilingData *tilingData_;

    int32_t needCoreNum_;
    int32_t threadNum_;
    int64_t batchSize_;
    int64_t outerSize_;
    int64_t gatherDimSize_;
    int64_t gatherSize_;
    int64_t innerSize_;
    int64_t xSize_;
    int64_t indicesSize_;
    int64_t ySize_;
    int64_t yOffsetBase_ = 0;
    int64_t indicesOffsetBase_ = 0;
    int64_t maxIndex_ = 0;
    int64_t curIndexSize_ = 0;
    bool negativeIndexSupport_;

    int64_t currentCoreElements_;
    int32_t blockIdx_;
};

template <typename INDICES_T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR axis, GM_ADDR y,
                                                     TileOps::GatherV2TilingData *tilingData)
{
    tilingData_ = tilingData;
    outerSize_ = static_cast<int64_t>(tilingData_->outerSize);
    gatherDimSize_ = static_cast<int64_t>(tilingData_->gatherDimSize);
    gatherSize_ = static_cast<int64_t>(tilingData_->gatherSize);
    innerSize_ = static_cast<int64_t>(tilingData_->innerSize);
    negativeIndexSupport_ = static_cast<bool>(tilingData_->negativeIndexSupport);

    xGm_.SetGlobalBuffer((__gm__ int8_t *)x);

    indicesGm_.SetGlobalBuffer((__gm__ INDICES_T *)indices);
    yGm_.SetGlobalBuffer((__gm__ int8_t *)y);
    pipe_.InitBuffer(inQueue_, BUFFER_NUM_SIMD, tilingData_->maxElement * tilingData_->dtypeSize);
    pipe_.InitBuffer(indexBuf_, tilingData_->indiceUbSize);
    maxIndex_ = tilingData_->indiceUbSize / sizeof(INDICES_T);
}

template <typename INDICES_T>
template <typename T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::CopyIn(LocalTensor<T> xLocal, GlobalTensor<T> xGm, int64_t offset,
                                                       uint32_t nBurst, uint32_t copyLen)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(xLocal, xGm[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename INDICES_T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen;
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    LocalTensor<int8_t> yLocal = inQueue_.DeQue<int8_t>();
    // Fix: Use MTE2_MTE3 instead of V_MTE3. The gather_v2 kernel is a pure
    // DMA pipeline (MTE2 load -> MTE3 store) with no vector computation.
    // V_MTE3 waits for Vector engine completion, but no vector ops exist,
    // so MTE3 can start before MTE2 finishes loading data into UB.
    // With BS>1 (many tiles), MTE3 wins the race and reads stale/uninitialized
    // UB data. MTE2_MTE3 correctly ensures MTE2 completes before MTE3 starts.
    event_t eventIdMTE2toMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    SetFlag<HardEvent::MTE2_MTE3>(eventIdMTE2toMTE3);
    WaitFlag<HardEvent::MTE2_MTE3>(eventIdMTE2toMTE3);
    DataCopyPad(yGm_[offset], yLocal, dataCoptExtParams);
    inQueue_.FreeTensor(yLocal);
}

template <typename INDICES_T>
__aicore__ inline INDICES_T Gatherv2Simd<INDICES_T>::GetIndex(int64_t idx, int64_t endIdx)
{
    if (idx >= indicesOffsetBase_ + curIndexSize_) {
        int64_t startBIdx = idx / gatherSize_;
        int64_t startGIdx = idx % gatherSize_;
        int64_t endBIdx = endIdx / gatherSize_;
        int64_t endGIdx = endIdx % gatherSize_;
        int64_t copyLen = 0;
        if (maxIndex_ >= (endBIdx - startBIdx + 1) * gatherSize_) {
            copyLen = (endBIdx - startBIdx + 1) * gatherSize_;
            indicesOffsetBase_ = startBIdx * gatherSize_;
        } else if (maxIndex_ >= gatherSize_) {
            int64_t maxBSize = maxIndex_ / gatherSize_;
            copyLen = startBIdx + maxBSize > endBIdx ? (endBIdx - startBIdx + 1) * gatherSize_ : maxBSize * gatherSize_;
            indicesOffsetBase_ = startBIdx * gatherSize_;
        } else {
            copyLen = startGIdx + maxIndex_ >= gatherSize_ ? gatherSize_ - idx : maxIndex_;
            indicesOffsetBase_ = idx;
        }
        curIndexSize_ = copyLen;
        LocalTensor<INDICES_T> tmpLocal = indexBuf_.Get<INDICES_T>();
        CopyIn(tmpLocal, indicesGm_, indicesOffsetBase_, 1, copyLen);

        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<INDICES_T> indexLocal = indexBuf_.Get<INDICES_T>();
    return indexLocal.GetValue(idx - indicesOffsetBase_);
}
template <typename INDICES_T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::NoSplitColProcess(int64_t colsAlign)
{
    int64_t onceMaxRows = tilingData_->maxElement * tilingData_->dtypeSize / colsAlign;
    int64_t loopNum = (currentCoreElements_ + onceMaxRows - 1) / onceMaxRows;

    // indice -> b, g
    // output -> b, o, g, i
    int64_t yStart = yOffsetBase_;
    int64_t yEnd = yOffsetBase_ + currentCoreElements_;
    int64_t endBatch = yEnd / (outerSize_ * gatherSize_);
    int64_t endGIdx = yEnd % gatherSize_;
    int64_t indiceEndIdx = endBatch * gatherSize_ + endGIdx;
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t rows = (i == loopNum - 1) ? (currentCoreElements_ - i * onceMaxRows) : onceMaxRows;
        int64_t cols = tilingData_->innerSize;
        LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
        // Fix: Use MTE3_MTE2 instead of MTE3_V. We need MTE2 (CopyIn) to wait
        // for the previous iteration's MTE3 (CopyOut) to complete before reusing
        // the UB buffer. MTE3_V waits for Vector completion, but no vector ops
        // exist in this pure DMA pipeline, so the wait is ineffective.
        event_t eventIdMTE3toMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3toMTE2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3toMTE2);
        for (int64_t j = 0; j < rows; j++) {
            int64_t yIdx = yStart + i * onceMaxRows + j;
            int64_t batchI = yIdx / (outerSize_ * gatherSize_);
            int64_t outerI = yIdx % (outerSize_ * gatherSize_) / gatherSize_;
            int64_t gatherI = yIdx % gatherSize_;
            int64_t indiceOffset = batchI * gatherSize_ + gatherI;
            INDICES_T index = GetIndex(indiceOffset, indiceEndIdx);
            if (negativeIndexSupport_) {
                index = index < 0 ? index + gatherDimSize_ : index;
            }
            int64_t xIndex = ((batchI * outerSize_ + outerI) * gatherDimSize_ + index) * innerSize_;
            int64_t offset = xIndex * tilingData_->dtypeSize;
            if (index >= 0 && index < gatherDimSize_) {
                CopyIn(xLocal[j * colsAlign], xGm_, offset, 1, tilingData_->innerSize * tilingData_->dtypeSize);
            } else {
                assert((tilingData_->supportOutOfBoundIndex == 1), "Index %d out of range[%d %d)!\n", index, 0,
                       gatherDimSize_);
            }
        }
        inQueue_.EnQue<int8_t>(xLocal);
        int64_t yOffset = (yStart + i * onceMaxRows) * tilingData_->innerSize * tilingData_->dtypeSize;
        CopyOut(yOffset, rows, cols * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::SplitColProcess(int64_t colsAlign)
{
    // indice -> b, g
    // output -> b, o, g, i
    int64_t yStart = yOffsetBase_;
    int64_t yEnd = yOffsetBase_ + currentCoreElements_;
    int64_t endBatch = yEnd / (outerSize_ * gatherSize_);
    int64_t endGIdx = yEnd % gatherSize_;
    int64_t indiceEndIdx = endBatch * gatherSize_ + endGIdx;
    int64_t loopSize = (tilingData_->innerSize + tilingData_->maxElement - 1) / tilingData_->maxElement;
    for (int64_t i = 0; i < currentCoreElements_; i++) {
        int64_t yIdx = yStart + i;
        int64_t batchI = yIdx / (outerSize_ * gatherSize_);
        int64_t outerI = yIdx % (outerSize_ * gatherSize_) / gatherSize_;
        int64_t gatherI = yIdx % gatherSize_;
        int64_t indiceOffset = batchI * gatherSize_ + gatherI;
        INDICES_T index = GetIndex(indiceOffset, indiceEndIdx);
        if (negativeIndexSupport_) {
            index = index < 0 ? index + gatherDimSize_ : index;
        }
        int64_t xIndex = ((batchI * outerSize_ + outerI) * gatherDimSize_ + index) * innerSize_;
        int64_t yIndex = (yStart + i) * tilingData_->innerSize;
        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (tilingData_->innerSize - j * tilingData_->maxElement) :
                                                 tilingData_->maxElement;
            LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
            int64_t offset = (xIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
            if (index >= 0 && index < gatherDimSize_) {
                CopyIn(xLocal[0], xGm_, offset, 1, cols * tilingData_->dtypeSize);
            } else {
                assert((tilingData_->supportOutOfBoundIndex == 1), "Index %d out of range[%d %d)!\n", index, 0,
                       gatherDimSize_);
                // Fix: Use MTE3_MTE2 instead of MTE3_V for the same reason as
                // NoSplitColProcess — ensure previous MTE3 completes before
                // reusing the UB buffer in this pure DMA pipeline.
                event_t eventIdMTE3toMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3toMTE2);
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3toMTE2);
            }
            inQueue_.EnQue<int8_t>(xLocal);
            int64_t yOffset = (yIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
            CopyOut(yOffset, 1, cols * tilingData_->dtypeSize);
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void Gatherv2Simd<INDICES_T>::Process(uint16_t i, uint16_t j)
{
    if (i < tilingData_->lastCoreElements) {
        yOffsetBase_ = (tilingData_->perCoreElements + 1) * i;
        currentCoreElements_ = tilingData_->perCoreElements + 1;
    } else {
        yOffsetBase_ = tilingData_->perCoreElements * i + tilingData_->lastCoreElements;
        currentCoreElements_ = tilingData_->perCoreElements;
    }
    int64_t ubBlockSize = 32;
    // innerSize: 512 dtypeSize = 4
    int64_t colsAlign = (tilingData_->innerSize * tilingData_->dtypeSize + ubBlockSize - 1) / ubBlockSize * ubBlockSize; // 2048
    if (colsAlign <= tilingData_->maxElement * tilingData_->dtypeSize) {
        NoSplitColProcess(colsAlign);
    } else {
        SplitColProcess(colsAlign);
    }
}
}  // namespace gatherv2
#endif  // GATHER_V2_SIMD_H
