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
 * \file moe_sort_multi_core.h
 * \brief
 */
#ifndef MOE_VBS_ONE_CORE_H
#define MOE_VBS_ONE_CORE_H

#include "kernel_operator.h"
#include "moe_sort_base.h"
#include "moe_mrgsort.h"
#include "moe_mrgsort_out.h"

namespace MoeInitRouting {
using namespace AscendC;

class MoeSortMultiCore : public MoeSortBase {
public:
    __aicore__ inline MoeSortMultiCore(){};
    __aicore__ inline void Init(GM_ADDR expertForSourceRow, GM_ADDR sourceRow, GM_ADDR sortedExpertForSourceRow,
        GM_ADDR workspace, MoeInitRoutingTilingData *tilingData, TPipe *tPipe, uint16_t tileId, uint16_t numTiles);
    __aicore__ inline void Process();
    __aicore__ inline void VBSProcess();
    __aicore__ inline void SingleMSProcess(int64_t curRound);   // 单轮Merge sort
    __aicore__ inline void VMSProcess();
    __aicore__ inline void SortOutProcess(int64_t outRound);

private:
    __aicore__ inline void UBSortProcess(int64_t progress, int64_t size, int64_t sortNum);
    __aicore__ inline void OneCoreVMSProcess(int64_t listNum, int64_t perListElements, int64_t lastListElements);
     __aicore__ inline void SortOutProcess();
    __aicore__ inline void VBSCopyIn(int64_t progress, int64_t size, int64_t sortNum);
    __aicore__ inline void UBSortCompute(int64_t progress, int64_t size, int64_t sortNum);
    __aicore__ inline void VBSCopyOut(int64_t progress, int64_t size, int64_t sortNum);
    __aicore__ inline void InitMoeMrgSort(MoeMrgsort *sorter, int64_t listNum, int64_t coreOffset, int64_t loopOffset, int64_t round = 1);
    __aicore__ inline void InitMoeMrgSortOut(MoeMrgsortOut *sorter, int64_t listNum, int64_t coreOffset);

private:
    GlobalTensor<float> workspaceGms[2];

    const VBSComputeTilingData *vbsTilingData;
    const VMSMiddleComputeTilingData *vmsTilingData;
    const SortOutComputeTilingData *sortOutTilingData;

    // for MoeMrgsort
    MoeMrgsort mrgsorter;
    MoeMrgsortParam mrgsortParam;

    int64_t blockIdx;
    int64_t srcWsIndex = 0;

    int64_t listNum;
    int64_t perListElements;
    int64_t lastListElements;

    int64_t sortTotalLength;
    int64_t sortCoreLoops;
    int64_t sortCoreLoopElements;
    int64_t sortCoreLastLoopElements;
    int64_t oneLoopMaxElements;
    int64_t vbsTilingData_perCoreElements;

    static constexpr int64_t MAX_MRGSORT_LIST = 4;
};

__aicore__ inline void MoeSortMultiCore::VBSCopyIn(int64_t progress, int64_t size, int64_t sortNum)
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.AllocTensor<int32_t>();
    int64_t inOffset = progress * sortCoreLoopElements;
    DataCopyExtParams dataCopyParams{ static_cast<uint16_t>(1), static_cast<uint32_t>(size * sizeof(int32_t)), 0, 0,
        0 };
    DataCopyPadExtParams<int32_t> dataCopyPadParams{ false, 0, 0, 0 };
    DataCopyPad(inLocal[0], expertForSourceRowGm[inOffset], dataCopyParams, dataCopyPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    DataCopyPad(inLocal[sortNum], sourceRowGm[inOffset], dataCopyParams, dataCopyPadParams);   
    AscendC::PipeBarrier<PIPE_ALL>();
    sortDataCopyInQueue.EnQue(inLocal);
}

__aicore__ inline void MoeSortMultiCore::UBSortCompute(int64_t progress, int64_t size, int64_t sortNum)
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
    LocalTensor<int32_t> expertForSourceRowLocal = inLocal[0];
    LocalTensor<float> expertForSourceRowLocalFp32;

    expertForSourceRowLocalFp32 = expertForSourceRowLocal.ReinterpretCast<float>();
    Cast(expertForSourceRowLocalFp32, expertForSourceRowLocal, RoundMode::CAST_ROUND, sortNum);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(expertForSourceRowLocalFp32, expertForSourceRowLocalFp32, (float)-1, sortNum);
    AscendC::PipeBarrier<PIPE_V>();

    int64_t duplicateNum = size % ONE_REPEAT_SORT_NUM;
    if (duplicateNum > 0) {
        int duplicateIndex = size - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertForSourceRowLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> concatLocal;
#if !defined(__DAV_C310__) && !defined(__DAV_C220__)
    LocalTensor<float> tempTensor = tempBuffer.Get<float>(GetSortLen<float>(sortNum));
    Concat(concatLocal, expertForSourceRowLocalFp32, tempTensor, sortNum / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();
#else
    concatLocal = expertForSourceRowLocalFp32;
#endif

    LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(sortNum));
    LocalTensor<float> outLocal = sortDataCopyOutQueue.AllocTensor<float>();
    LocalTensor<uint32_t> sourceRowLocal;
    sourceRowLocal = inLocal[sortNum].ReinterpretCast<uint32_t>();
    Sort<float, true>(outLocal, concatLocal, sourceRowLocal, sortedLocal, sortNum / ONE_REPEAT_SORT_NUM);
    AscendC::PipeBarrier<PIPE_V>();

    sortDataCopyOutQueue.EnQue<float>(outLocal);
    sortDataCopyInQueue.FreeTensor(inLocal); 
}

__aicore__ inline void MoeSortMultiCore::VBSCopyOut(int64_t progress, int64_t size, int64_t sortNum)
{
    LocalTensor<float> outLocal = sortDataCopyOutQueue.DeQue<float>();
    DataCopy(workspaceGms[0][this->blockIdx * GetSortLen<float>(vbsTilingData_perCoreElements) +
        GetSortLen<float>(progress * sortCoreLoopElements)],
        outLocal, Align(GetSortLen<float>(size), sizeof(float)));
    AscendC::PipeBarrier<PIPE_ALL>();
    sortDataCopyOutQueue.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortMultiCore::InitMoeMrgSort(MoeMrgsort *sorter, int64_t listNum, int64_t coreOffset,
    int64_t loopOffset, int64_t round)
{
    GlobalTensor<float> srcWsGm = workspaceGms[srcWsIndex][blockIdx * coreOffset + loopOffset];
    LocalTensor<float> inLocal = sortDataCopyInQueue.AllocTensor<float>();
    LocalTensor<float> outLocal = sortDataCopyOutQueue.AllocTensor<float>();
    for (int64_t i = 0; i < listNum; i++) {
        LocalTensor<float> inLocalT = inLocal[GetSortLen<float>(oneLoopMaxElements) * i];
        sorter->SetInput(srcWsGm, inLocalT);
    }
    GlobalTensor<float> dstWsGm = workspaceGms[1 - srcWsIndex][blockIdx * coreOffset + loopOffset];
    sorter->SetOutput(dstWsGm, outLocal);
    sortDataCopyInQueue.FreeTensor(inLocal);
    sortDataCopyOutQueue.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortMultiCore::InitMoeMrgSortOut(MoeMrgsortOut *sorter, int64_t listNum, int64_t coreOffset)
{
    GlobalTensor<float> srcWsGm = workspaceGms[srcWsIndex];
    LocalTensor<float> inLocal = sortDataCopyInQueue.AllocTensor<float>();
    LocalTensor<float> outLocal = sortDataCopyOutQueue.AllocTensor<float>();

    for (int64_t i = 0; i < listNum; i++) {
        LocalTensor<float> inLocalT = inLocal[GetSortLen<float>(oneLoopMaxElements) * i];
        sorter->SetInput(srcWsGm, inLocalT);
    }

    LocalTensor<float> outLocalV = outLocal[oneLoopMaxElements * MAX_MRGSORT_LIST];
    sorter->SetOutput(this->sortedExpertForSourceRowGm, this->expandDstToSrcRowGm, outLocal, outLocalV);

    LocalTensor<float> tempBuffer =
        sortedBuffer.Get<float>(GetSortLen<float>(oneLoopMaxElements) * MAX_MRGSORT_LIST);
    sorter->SetBuffer(tempBuffer);
    sortDataCopyInQueue.FreeTensor(inLocal);
    sortDataCopyOutQueue.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortMultiCore::OneCoreVMSProcess(int64_t listNum, int64_t perListElements,
    int64_t lastListElements)
{
    int64_t coreOffset = GetSortLen<float>(this->vbsTilingData->perCoreElements);
    mrgsortParam.oneLoopMaxElements = this->sortOutTilingData->oneLoopMaxElements;

    for (int64_t i = 0; listNum >= 1; i++) {
        int64_t loops = (listNum + MAX_MRGSORT_LIST - 1) / MAX_MRGSORT_LIST;
        int64_t remainListNum = listNum - (loops - 1) * MAX_MRGSORT_LIST;

        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = perListElements;

        int64_t loopOffset = GetSortLen<float>(mrgsortParam.perListElements * MAX_MRGSORT_LIST);
        for (int64_t loop = 0; loop < loops - 1; loop++) {
            InitMoeMrgSort(&mrgsorter, MAX_MRGSORT_LIST, coreOffset, loop * loopOffset);
            mrgsorter.Init(&mrgsortParam);
            mrgsorter.Process();
        }

        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = lastListElements;
        InitMoeMrgSort(&mrgsorter, remainListNum, coreOffset, (loops - 1) * loopOffset);
        mrgsorter.Init(&mrgsortParam);
        mrgsorter.Process();

        listNum = loops;
        lastListElements = perListElements * (remainListNum - 1) + lastListElements;
        perListElements = perListElements * MAX_MRGSORT_LIST;
        srcWsIndex = (srcWsIndex + 1) % WORK_GM_NUM;

        if (loops == 1) {
            break;
        }
    }
}

__aicore__ inline void MoeSortMultiCore::UBSortProcess(int64_t progress, int64_t size, int64_t sortNum)
{
    VBSCopyIn(progress, size, sortNum);
    UBSortCompute(progress, size, sortNum);
    VBSCopyOut(progress, size, sortNum);
}

__aicore__ inline void MoeSortMultiCore::VBSProcess()
{
    if (this->blockIdx < this->vbsTilingData->needCoreNum) {
        int64_t sortNum = Ceil(sortCoreLoopElements, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
        for (int64_t loop = 0; loop < sortCoreLoops - 1; loop++) {
            UBSortProcess(loop, sortCoreLoopElements, sortNum);
        }

        sortNum = Ceil(sortCoreLastLoopElements, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
        UBSortProcess(sortCoreLoops - 1, sortCoreLastLoopElements, sortNum);
        if (sortCoreLoops > 1) {
            OneCoreVMSProcess(sortCoreLoops, sortCoreLoopElements, sortCoreLastLoopElements);
        }
    }
    // SyncAll();
}

__aicore__ inline void MoeSortMultiCore::VMSProcess()
{
    int64_t currentStageNeedCoreNum = this->vmsTilingData->needCoreNum;
    perListElements = this->vbsTilingData->perCoreElements;
    lastListElements = this->vbsTilingData->lastCoreElements;
    listNum = this->vbsTilingData->needCoreNum;

    for (; listNum > MAX_MRGSORT_LIST;) {
        currentStageNeedCoreNum = Ceil(listNum, MAX_MRGSORT_LIST);
        int64_t coreOffset = GetSortLen<float>(perListElements * MAX_MRGSORT_LIST);
        int64_t remainListNum = listNum - (currentStageNeedCoreNum - 1) * MAX_MRGSORT_LIST;

        if (this->blockIdx < currentStageNeedCoreNum - 1) {
            mrgsortParam.perListElements = perListElements;
            mrgsortParam.lastListElements = perListElements;
            mrgsortParam.oneLoopMaxElements = this->sortOutTilingData->oneLoopMaxElements;
            InitMoeMrgSort(&mrgsorter, MAX_MRGSORT_LIST, coreOffset, 0);
            mrgsorter.Init(&mrgsortParam);
            mrgsorter.Process();
        } else if (this->blockIdx == currentStageNeedCoreNum - 1) {
            mrgsortParam.perListElements = perListElements;
            mrgsortParam.lastListElements = lastListElements;
            mrgsortParam.oneLoopMaxElements = this->sortOutTilingData->oneLoopMaxElements;
            InitMoeMrgSort(&mrgsorter, remainListNum, coreOffset, 0);
            mrgsorter.Init(&mrgsortParam);
            mrgsorter.Process();
        }
        listNum = currentStageNeedCoreNum;
        currentStageNeedCoreNum = Ceil(listNum, MAX_MRGSORT_LIST);
        srcWsIndex = (srcWsIndex + 1) % WORK_GM_NUM;

        lastListElements = perListElements * (remainListNum - 1) + lastListElements;
        perListElements = perListElements * MAX_MRGSORT_LIST;
        SyncAll();
    }
}

__aicore__ inline void MoeSortMultiCore::SingleMSProcess(int64_t curRound)
{
    // 当前轮，需要合并的区间数
    listNum = Ceil(this->vbsTilingData->needCoreNum, 1 << 2*(curRound-1));
    // 当前轮，需要的核数
    int64_t currentStageNeedCoreNum = Ceil(listNum, MAX_MRGSORT_LIST);
    // 每经过一轮merge sort，每个区间的元素个数*4 = 1<<2
    perListElements = this->vbsTilingData->perCoreElements * (1 << 2*(curRound-1));
    // 尾数据处理，前面的核每个负责4个区间的合并，最后一个核需要合并的区间数
    int64_t remainListNum = listNum - (currentStageNeedCoreNum - 1) * MAX_MRGSORT_LIST;
    // 总的元素个数
    int64_t totalElmCnt = this->vbsTilingData->perCoreElements * (this->vbsTilingData->needCoreNum - 1) + this->vbsTilingData->lastCoreElements;
    // 除最后一个区间外，其它区间的元素个数
    int64_t exceptLastElmCnt = (listNum - 1) * perListElements;
    lastListElements = totalElmCnt - exceptLastElmCnt;

    int64_t coreOffset = GetSortLen<float>(perListElements * MAX_MRGSORT_LIST);
    
    // merge sort中间数据在workspaceGms[0]和workspaceGms[1]之间pingpong，srcWsIndex指示哪个是输入，另一个是输出，
    // 区间排序后，区间排序结果存放于workspaceGms[0]，所以第一轮merge sort输入srcWsIndex为0，第二轮输入srcWsIndex为1，第三轮为0，如此循环，
    // 因此，可以得到srcWsIndex与curRound的计算关系
    srcWsIndex = (curRound + 1) % WORK_GM_NUM;

    if (this->blockIdx < currentStageNeedCoreNum - 1) {
        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = perListElements;
        mrgsortParam.oneLoopMaxElements = oneLoopMaxElements; //this->sortOutTilingData->oneLoopMaxElements;
        InitMoeMrgSort(&mrgsorter, MAX_MRGSORT_LIST, coreOffset, 0, curRound);
        mrgsorter.Init(&mrgsortParam);
        mrgsorter.Process();
    } else if (this->blockIdx == currentStageNeedCoreNum - 1) {
        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = lastListElements;
        mrgsortParam.oneLoopMaxElements = oneLoopMaxElements; //this->sortOutTilingData->oneLoopMaxElements;
        InitMoeMrgSort(&mrgsorter, remainListNum, coreOffset, 0);
        mrgsorter.Init(&mrgsortParam);
        mrgsorter.Process();
    }
}

__aicore__ inline void MoeSortMultiCore::SortOutProcess()
{
    if (this->blockIdx < 1) {
        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = lastListElements;
        mrgsortParam.oneLoopMaxElements = this->sortOutTilingData->oneLoopMaxElements;

        MoeMrgsortOut sorter;
        InitMoeMrgSortOut(&sorter, listNum, GetSortLen<float>(perListElements));
        sorter.Init(&mrgsortParam, pipe);
        sorter.Process();
    }
    // SyncAll();
}

__aicore__ inline void MoeSortMultiCore::SortOutProcess(int64_t outRound)
{
    // 当前轮，需要合并的区间数
    listNum = Ceil(this->vbsTilingData->needCoreNum, 1 << 2*(outRound-1));
    // 每经过一轮merge sort，每个区间的元素个数*4 = 1<<2
    perListElements = this->vbsTilingData->perCoreElements * (1 << 2*(outRound-1));
    // 总的元素个数
    int64_t totalElmCnt = this->vbsTilingData->perCoreElements * (this->vbsTilingData->needCoreNum - 1) + this->vbsTilingData->lastCoreElements;
    // 除最后一个区间外，其它区间的元素个数
    int64_t exceptLastElmCnt = (listNum - 1) * perListElements;
    lastListElements = totalElmCnt - exceptLastElmCnt;
    srcWsIndex = (outRound + 1) % WORK_GM_NUM;

    if (this->blockIdx < 1) {
        mrgsortParam.perListElements = perListElements;
        mrgsortParam.lastListElements = lastListElements;
        mrgsortParam.oneLoopMaxElements = this->sortOutTilingData->oneLoopMaxElements;

        MoeMrgsortOut sorter;
        InitMoeMrgSortOut(&sorter, listNum, GetSortLen<float>(perListElements));
        sorter.Init(&mrgsortParam, pipe);
        sorter.Process();
    }
}

__aicore__ inline void MoeSortMultiCore::Init(GM_ADDR expertForSourceRow, GM_ADDR sourceRow,
    GM_ADDR sortedExpertForSourceRow, GM_ADDR workspace, MoeInitRoutingTilingData *tilingData, TPipe *tPipe,
    uint16_t tileId, uint16_t numTiles)
{
    this->totalLength = tilingData->n * tilingData->k;
    this->coreNum = tilingData->coreNum;
    this->vbsTilingData = &(tilingData->vbsComputeParamsOp);
    this->vmsTilingData = &(tilingData->vmsMiddleComputeParamsOp);
    this->sortOutTilingData = &(tilingData->sortOutComputeParamsOp);
    oneLoopMaxElements = tilingData->sortOutComputeParamsOp.oneLoopMaxElements;
    vbsTilingData_perCoreElements = this->vbsTilingData->perCoreElements;

    this->blockIdx = tileId;
    this->tileLength = this->vbsTilingData->perCorePerLoopElements;
    this->sortTotalLength = this->vbsTilingData->perCoreElements;
    if (this->blockIdx == tilingData->vbsComputeParamsOp.needCoreNum - 1) {
        this->tileLength = this->vbsTilingData->lastCorePerLoopElements;
        this->sortTotalLength = this->vbsTilingData->lastCoreElements;
    }

    // VBS param init
    if (this->blockIdx == this->vbsTilingData->needCoreNum - 1) {
        sortCoreLoops = this->vbsTilingData->lastCoreLoops;
        sortCoreLoopElements = this->vbsTilingData->lastCorePerLoopElements;
        sortCoreLastLoopElements = this->vbsTilingData->lastCoreLastLoopElements;
    } else {
        sortCoreLoops = this->vbsTilingData->perCoreLoops;
        sortCoreLoopElements = this->vbsTilingData->perCorePerLoopElements;
        sortCoreLastLoopElements = this->vbsTilingData->perCoreLastLoopElements;
    }

    this->pipe = tPipe;
    int64_t coreNum = numTiles;
    expertForSourceRowGm.SetGlobalBuffer((__gm__ int32_t *)expertForSourceRow +
        this->blockIdx * tilingData->vbsComputeParamsOp.perCoreElements,
        this->sortTotalLength);
    sourceRowGm.SetGlobalBuffer((__gm__ int32_t *)sourceRow +
        this->blockIdx * tilingData->vbsComputeParamsOp.perCoreElements,
        this->sortTotalLength);

    sortedExpertForSourceRowGm.SetGlobalBuffer((__gm__ int32_t *)sortedExpertForSourceRow, this->totalLength);
    expandDstToSrcRowGm.SetGlobalBuffer((__gm__ int32_t *)workspace, Align(this->totalLength, sizeof(int32_t)));

    // key and value
    int64_t kvFactor = 2;
    workspaceGms[0].SetGlobalBuffer((__gm__ float *)workspace + Align(this->totalLength, sizeof(int32_t)) +
        coreNum * INT32_ONE_BLOCK_NUM * kvFactor,
        Align(this->totalLength, sizeof(int32_t)) * kvFactor);
    workspaceGms[1].SetGlobalBuffer((__gm__ float *)workspace + Align(this->totalLength, sizeof(int32_t)) +
        coreNum * INT32_ONE_BLOCK_NUM * SYNC_GM_NUM + Align(this->totalLength, sizeof(int32_t)) * kvFactor,
        Align(this->totalLength, sizeof(int32_t)) * kvFactor);

    int64_t bufferSize = Ceil(Max(this->sortOutTilingData->oneLoopMaxElements * MAX_MRGSORT_LIST, sortCoreLoopElements),
        ONE_REPEAT_SORT_NUM) *
        ONE_REPEAT_SORT_NUM * sizeof(int32_t) * kvFactor;
    pipe->InitBuffer(sortDataCopyInQueue, bufferNum, bufferSize);
    pipe->InitBuffer(sortDataCopyOutQueue, bufferNum, bufferSize);
    pipe->InitBuffer(sortedBuffer, bufferSize);
#if !defined(__DAV_C310__) && !defined(__DAV_C220__)
    pipe->InitBuffer(tempBuffer, bufferSize);
#endif
}

__aicore__ inline void MoeSortMultiCore::Process()
{
    VBSProcess();
    VMSProcess();
    SortOutProcess();
}
} // namespace MoeInitRouting
#endif // MOE_VBS_ONE_CORE_H