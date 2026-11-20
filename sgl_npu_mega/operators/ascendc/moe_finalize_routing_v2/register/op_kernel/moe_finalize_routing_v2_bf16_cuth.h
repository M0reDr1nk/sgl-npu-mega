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
 * \file moe_finalize_routing_v2_bf16_cuth.h
 * \brief
 */
#ifndef MOE_FINALIZE_ROUTING_V2_BF16_CUTH
#define MOE_FINALIZE_ROUTING_V2_BF16_CUTH

#include "moe_finalize_routing_v2_common.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../op_host/moe_finalize_routing_v2_tiling.h"

namespace MoeFinalizeRoutingV2 {

using namespace AscendC;

template <typename T, typename ScaleT, const bool ISBIASEXIST>
class MoeFinalizeRoutingV2Bf16Cuth {
public:
    __aicore__ inline MoeFinalizeRoutingV2Bf16Cuth(
        const MoeFinalizeRoutingV2TilingData &tilingData,
        TPipe &pipe) : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR expandedPermutedRows, GM_ADDR expandedSrcToDstRow, GM_ADDR skip1, 
        GM_ADDR skip2, GM_ADDR bias, GM_ADDR scales, GM_ADDR expertForSourceRow, GM_ADDR out, GM_ADDR workspace,
        uint16_t tileIdx);
    __aicore__ inline void Process(uint16_t tileIdx);

private:
    __aicore__ inline void CkechColAlignment();
    __aicore__ inline void CopyIn(int64_t nLoopIdx, int64_t bias, int64_t dataLen, bool isPadH, int64_t rightPaddingH);
    __aicore__ inline void Compute(int64_t nLoopIdx, int64_t bias, int64_t dataLen,
        bool isPadH, int64_t rightPaddingH, uint16_t tileIdx);
    __aicore__ inline void CopyOut(int64_t nLoopIdx, int64_t bias, int64_t dataLen);
    __aicore__ inline int64_t AlignmentProcess(int64_t param);
    __aicore__ inline int64_t PadProcessT(int64_t param);
    __aicore__ inline int64_t ScaleAlignmentProcess(int64_t param);
    __aicore__ inline int64_t PadProcessScale(int64_t param);
    __aicore__ inline float ScaleToFloat(ScaleT value);

private:
    TPipe &pipe_;
    const MoeFinalizeRoutingV2TilingData &tilingData_;
    TQue<QuePosition::VECIN, 1> skip1Queue_;
    TQue<QuePosition::VECIN, 1> skip2Queue_;
    TQue<QuePosition::VECIN, 1> scalesQueue_;
    TQue<QuePosition::VECIN, 1> expertForSourceRowQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;

    TBuf<QuePosition::VECCALC> expandedPermutedRowsBufDb0_;
    TBuf<QuePosition::VECCALC> biasBufDb0_;
    TBuf<QuePosition::VECCALC> expandedPermutedRowsBufDb1_;
    TBuf<QuePosition::VECCALC> biasBufDb1_;

    TBuf<QuePosition::VECCALC> skip1CastBuf_;
    TBuf<QuePosition::VECCALC> skip2CastBuf_;
    TBuf<QuePosition::VECCALC> biasCastBuf0_;
    TBuf<QuePosition::VECCALC> expandedPermutedRowsCastBuf0_;
    TBuf<QuePosition::VECCALC> biasCastBuf1_;
    TBuf<QuePosition::VECCALC> expandedPermutedRowsCastBuf1_;

    GlobalTensor<T> gmExpandedPermutedRows_;
    GlobalTensor<T> gmSkip1_;
    GlobalTensor<T> gmSkip2_;
    GlobalTensor<T> gmBias_;
    GlobalTensor<ScaleT> gmScales_;
    GlobalTensor<int32_t> gmExpandedSrcToDstRow_;
    GlobalTensor<int32_t> gmExpertForSourceRow_;
    GlobalTensor<T> gmOut_;

    int64_t workspace_{0};

    // input number
    int64_t inputSkipIdx_{0};
    int64_t inputScalesAndExpertIdx_{0};
    int64_t outputIdx_{0};
    int64_t curCoreHandleNumPerLoop_{0};
    int64_t currentTokenIdx_{0};

    const int64_t onceAlgnNum_{ONE_BLK_SIZE / static_cast<int64_t>(sizeof(T))};
    const int64_t scaleOnceAlgnNum_{ONE_BLK_SIZE / static_cast<int64_t>(sizeof(ScaleT))};

    bool isPadNormalH_ = false;
    bool isPadUnnormalH_ = false;
    bool isPadK_ = false;
    bool isPadKInt32_ = false;
    bool initFlag_ = true;
    uint16_t rightPaddingNormalH_ = 0;
    uint16_t rightPaddingUnnormalH_ = 0;
    uint16_t rightPaddingK_ = 0;
    uint16_t rightPaddingKInt32_ = 0;
};

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline int64_t MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::AlignmentProcess(int64_t param)
{
    return (param + onceAlgnNum_ - 1) / onceAlgnNum_ * onceAlgnNum_;
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline int64_t MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::PadProcessT(int64_t param)
{
    return  onceAlgnNum_ - param % onceAlgnNum_;
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline int64_t MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::ScaleAlignmentProcess(int64_t param)
{
    return (param + scaleOnceAlgnNum_ - 1) / scaleOnceAlgnNum_ * scaleOnceAlgnNum_;
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline int64_t MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::PadProcessScale(int64_t param)
{
    return scaleOnceAlgnNum_ - param % scaleOnceAlgnNum_;
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline float MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::ScaleToFloat(ScaleT value)
{
    if constexpr (IsSameType<ScaleT, float>::value) {
        return value;
    } else {
        return ToFloat(value);
    }
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::CkechColAlignment()
{
    if (tilingData_.normalH * sizeof(T) % ONE_BLK_SIZE) {
        isPadNormalH_ = true;
        rightPaddingNormalH_ = PadProcessT(tilingData_.normalH);
    }

    if (tilingData_.unnormalH * sizeof(T) % ONE_BLK_SIZE) {
        isPadUnnormalH_ = true;
        rightPaddingUnnormalH_ = PadProcessT(tilingData_.unnormalH);
    }

    if (tilingData_.K * sizeof(ScaleT) % ONE_BLK_SIZE) {
        isPadK_ = true;
        rightPaddingK_ = PadProcessScale(tilingData_.K);
    }

   if (tilingData_.K * INT32_BYTES % ONE_BLK_SIZE) {
        isPadKInt32_ = true;
        rightPaddingKInt32_ = PadProcessInt32(tilingData_.K);
    }
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::Init(GM_ADDR expandedPermutedRows,
    GM_ADDR expandedSrcToDstRow, GM_ADDR skip1,GM_ADDR skip2,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR expertForSourceRow, GM_ADDR out,
    GM_ADDR workspace,uint16_t tileIdx)
{
    const bool nHParallel = tilingData_.nHParallelMode != 0;
    if (nHParallel) {
        // Each loop handles exactly one (token, H-slice) task.
        curCoreHandleNumPerLoop_ = 1;
    } else if (tileIdx + 1 == tilingData_.usedCoreNum) {
        curCoreHandleNumPerLoop_ = tilingData_.tailCoreHandleNumPerLoop;
    } else {
        curCoreHandleNumPerLoop_ = tilingData_.normalCoreHandleNumPerLoop;
    }

    CkechColAlignment();

    // gmInput分核 && 输入偏移量初始化
    inputSkipIdx_ = nHParallel ? 0 : tileIdx * tilingData_.normalCoreHandleNum * tilingData_.H;
    const int64_t skipBufferSize = nHParallel ? tilingData_.totalRowNum * tilingData_.H :
        tilingData_.normalCoreHandleNum * tilingData_.H;
    if (tilingData_.skip1IsNull == 0) {
        gmSkip1_.SetGlobalBuffer((__gm__ T *)skip1 + inputSkipIdx_, skipBufferSize);
    }
    pipe_.InitBuffer(skip1Queue_, 1, tilingData_.normalCoreHandleNumPerLoop * AlignmentProcess(tilingData_.normalH) * sizeof(T));
    if (tilingData_.skip2IsNull == 0) {
        gmSkip2_.SetGlobalBuffer((__gm__ T *)skip2 + inputSkipIdx_, skipBufferSize);
        pipe_.InitBuffer(skip2Queue_, 1, tilingData_.normalCoreHandleNumPerLoop * AlignmentProcess(tilingData_.normalH) * sizeof(T));
        pipe_.InitBuffer(skip2CastBuf_, tilingData_.normalCoreHandleNumPerLoop * AlignmentProcess(tilingData_.normalH) * sizeof(float));
    }

    inputScalesAndExpertIdx_ = nHParallel ? 0 : tileIdx * tilingData_.normalCoreHandleNum * tilingData_.K;
    const int64_t routeBufferSize = nHParallel ? tilingData_.totalRowNum * tilingData_.K :
        tilingData_.normalCoreHandleNum * tilingData_.K;
    if (tilingData_.scalesIsNull == 0) {
        gmScales_.SetGlobalBuffer((__gm__ ScaleT *)scales + inputScalesAndExpertIdx_, routeBufferSize);
        pipe_.InitBuffer(scalesQueue_, BUFFER_NUM,
            tilingData_.normalCoreHandleNumPerLoop * ScaleAlignmentProcess(tilingData_.K) * sizeof(ScaleT));
    }

    gmExpandedSrcToDstRow_.SetGlobalBuffer((__gm__ int32_t *)expandedSrcToDstRow, tilingData_.totalRowNum * tilingData_.K);

    outputIdx_ = nHParallel ? 0 : tileIdx * tilingData_.normalCoreHandleNum * tilingData_.H;
    gmOut_.SetGlobalBuffer((__gm__ T *)out + outputIdx_, skipBufferSize);

    gmExpandedPermutedRows_.SetGlobalBuffer((__gm__ T *)expandedPermutedRows, tilingData_.totalRowNum * tilingData_.K * tilingData_.H);
    
    if constexpr (ISBIASEXIST) {
        gmBias_.SetGlobalBuffer((__gm__ T *)bias, tilingData_.biasRowNum * tilingData_.H);
        pipe_.InitBuffer(biasBufDb0_, AlignmentProcess(tilingData_.normalH) * sizeof(T));
        pipe_.InitBuffer(biasBufDb1_, AlignmentProcess(tilingData_.normalH) * sizeof(T));
        pipe_.InitBuffer(biasCastBuf0_, AlignmentProcess(tilingData_.normalH) * sizeof(float));
        pipe_.InitBuffer(biasCastBuf1_, AlignmentProcess(tilingData_.normalH) * sizeof(float));
        gmExpertForSourceRow_.SetGlobalBuffer((__gm__ int32_t *)expertForSourceRow + inputScalesAndExpertIdx_,
                                routeBufferSize);
        pipe_.InitBuffer(expertForSourceRowQueue_, BUFFER_NUM,
                        tilingData_.normalCoreHandleNumPerLoop * Int32AlignmentProcess(tilingData_.K) * sizeof(int32_t));
    }

    // 申请 buffer 空间
    pipe_.InitBuffer(expertForSourceRowQueue_, BUFFER_NUM,
                    tilingData_.normalCoreHandleNumPerLoop * Int32AlignmentProcess(tilingData_.K) * sizeof(int32_t));
    pipe_.InitBuffer(outQueue_, BUFFER_NUM, tilingData_.normalCoreHandleNumPerLoop * AlignmentProcess(tilingData_.normalH) * sizeof(T));

    pipe_.InitBuffer(expandedPermutedRowsBufDb0_, AlignmentProcess(tilingData_.normalH) * sizeof(T));

    pipe_.InitBuffer(expandedPermutedRowsBufDb1_, AlignmentProcess(tilingData_.normalH) * sizeof(T));


    pipe_.InitBuffer(skip1CastBuf_, tilingData_.normalCoreHandleNumPerLoop * AlignmentProcess(tilingData_.normalH) * sizeof(float));

    pipe_.InitBuffer(expandedPermutedRowsCastBuf0_, AlignmentProcess(tilingData_.normalH) * sizeof(float));

    pipe_.InitBuffer(expandedPermutedRowsCastBuf1_, AlignmentProcess(tilingData_.normalH) * sizeof(float));
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::CopyIn(int64_t nLoopIdx, int64_t bias, int64_t dataLen,
    bool isPadH, int64_t rightPaddingH)
{
    const int64_t tokenInBuffer = tilingData_.nHParallelMode != 0 ? currentTokenIdx_ :
        nLoopIdx / (tilingData_.hSliceNum + 1);
    LocalTensor<ScaleT> scalesLocal;
    if (tilingData_.scalesIsNull == 0) {
        scalesLocal = scalesQueue_.AllocTensor<ScaleT>();
    }
    LocalTensor<int32_t> expertForSourceRowLocal;
    if constexpr (ISBIASEXIST) {
        expertForSourceRowLocal = expertForSourceRowQueue_.AllocTensor<int32_t>();
    }
    LocalTensor<T> skip1Local;
    if (tilingData_.skip1IsNull == 0) {
        skip1Local = skip1Queue_.AllocTensor<T>();
    }
    LocalTensor<T> skip2Local;
    if (tilingData_.skip2IsNull == 0) {
        skip2Local = skip2Queue_.AllocTensor<T>();
    }

    // ---------------------------- [Skip] -------------------------------
    DataCopyParams copyParamsSkip{1, static_cast<uint16_t>(dataLen * sizeof(T)), 0, 0};
    DataCopyPadParams padParamsSkip{isPadH, 0, static_cast<uint8_t>(rightPaddingH), 0};
    if (tilingData_.skip1IsNull == 0) {
#ifndef __CCE_KT_TEST__
        DataCopyPad(skip1Local, gmSkip1_[tokenInBuffer * tilingData_.H + bias], copyParamsSkip, padParamsSkip);
#endif
    }
    if (tilingData_.skip2IsNull == 0) {
#ifndef __CCE_KT_TEST__
        DataCopyPad(skip2Local, gmSkip2_[tokenInBuffer * tilingData_.H + bias], copyParamsSkip, padParamsSkip);
#endif
    }

    // ---------------------------- [Scales] -------------------------------
    if (tilingData_.scalesIsNull == 0) {
        DataCopyParams copyParamsScales{1, static_cast<uint16_t>(tilingData_.K * sizeof(ScaleT)), 0, 0};
        DataCopyPadParams padParamsScales{isPadK_, 0, static_cast<uint8_t>(rightPaddingK_), 0};
#ifndef __CCE_KT_TEST__
        DataCopyPad(scalesLocal, gmScales_[tokenInBuffer * tilingData_.K], copyParamsScales, padParamsScales);
#endif
    }
    // ---------------------------- [Expert] -------------------------------
    if constexpr (ISBIASEXIST) {
        DataCopyParams copyParamsExpert{1, static_cast<uint16_t>(tilingData_.K * sizeof(int32_t)), 0, 0};
        DataCopyPadParams padParamsExpert{isPadKInt32_, 0, static_cast<uint8_t>(rightPaddingKInt32_), 0};
#ifndef __CCE_KT_TEST__
        DataCopyPad(expertForSourceRowLocal, gmExpertForSourceRow_[tokenInBuffer * tilingData_.K],
            copyParamsExpert, padParamsExpert);
#endif
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    if (tilingData_.skip2IsNull == 0) {
        skip2Queue_.EnQue(skip2Local);
    }
    if (tilingData_.skip1IsNull == 0) {
        skip1Queue_.EnQue(skip1Local);
    }
    if (tilingData_.scalesIsNull == 0) {
        scalesQueue_.EnQue(scalesLocal);
    }
    if constexpr (ISBIASEXIST) {
        expertForSourceRowQueue_.EnQue(expertForSourceRowLocal);
    }
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::Compute(int64_t nLoopIdx, int64_t bias, int64_t dataLen,
    bool isPadH, int64_t rightPaddingH, uint16_t tileIdx)
{
    const int64_t tokenIndex = tilingData_.nHParallelMode != 0 ? currentTokenIdx_ :
        nLoopIdx / (tilingData_.hSliceNum + 1) + tileIdx * tilingData_.normalCoreHandleNum;
    LocalTensor<T> outLocal = outQueue_.AllocTensor<T>();
    LocalTensor<ScaleT> scalesLocal;
    if (tilingData_.scalesIsNull == 0) {
        scalesLocal = scalesQueue_.DeQue<ScaleT>();
    }
    LocalTensor<float> skip1CastUb = skip1CastBuf_.Get<float>();
    LocalTensor<T> skip1Local;
    if (tilingData_.skip1IsNull == 0) {
        skip1Local = skip1Queue_.DeQue<T>();
        Cast(skip1CastUb, skip1Local, RoundMode::CAST_NONE, AlignmentProcess(dataLen));
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<T> skip2Local;
    LocalTensor<float> skip2CastUb;
    if (tilingData_.skip2IsNull == 0) {
        skip2Local = skip2Queue_.DeQue<T>();
        skip2CastUb = skip2CastBuf_.Get<float>();
        Cast(skip2CastUb, skip2Local, RoundMode::CAST_NONE, AlignmentProcess(dataLen));
        PipeBarrier<PIPE_V>();
    }
    if ((tilingData_.skip1IsNull == 0) && (tilingData_.skip2IsNull == 0)) {
        Add(skip1CastUb, skip1CastUb, skip2CastUb, AlignmentProcess(dataLen));
    } else if ((tilingData_.skip1IsNull == 0) && (tilingData_.skip2IsNull == 1)) {
        Adds(skip1CastUb, skip1CastUb, float(0.0), AlignmentProcess(dataLen));
    } else if ((tilingData_.skip1IsNull == 1) && (tilingData_.skip2IsNull == 0)) {
        Adds(skip1CastUb, skip2CastUb, float(0.0), AlignmentProcess(dataLen));
    } else {
        initFlag_ = false;
    }
    if (tilingData_.roundRoutedBeforeSkip) {
        // Keep the dequeued skip tensors intact until routed accumulation is done.
        // The first expert initializes the FP32 accumulator independently.
        initFlag_ = false;
    }
    LocalTensor<T> expandedPermutedTmpUbDb0 = expandedPermutedRowsBufDb0_.Get<T>();
    LocalTensor<T> expandedPermutedTmpUbDb1 = expandedPermutedRowsBufDb1_.Get<T>();
    LocalTensor<float> expandedPermutedRowsCastUb0 = expandedPermutedRowsCastBuf0_.Get<float>();
    LocalTensor<float> expandedPermutedRowsCastUb1 = expandedPermutedRowsCastBuf1_.Get<float>();

    LocalTensor<int32_t> expertForSourceRowLocal;
    LocalTensor<T> biasTmpUbDb0;
    LocalTensor<T> biasTmpUbDb1;
    LocalTensor<float> biasCastUb0;
    LocalTensor<float> biasCastUb1;
    if constexpr (ISBIASEXIST) {
        biasTmpUbDb0 = biasBufDb0_.Get<T>();
        biasTmpUbDb1 = biasBufDb1_.Get<T>();
        biasCastUb0 = biasCastBuf0_.Get<float>();
        biasCastUb1 = biasCastBuf1_.Get<float>();
        expertForSourceRowLocal = expertForSourceRowQueue_.DeQue<int32_t>();
    }

    DataCopyParams copyParams{1, static_cast<uint16_t>(dataLen * sizeof(T)), 0, 0};
    DataCopyPadParams padParams{isPadH, 0, static_cast<uint8_t>(rightPaddingH), 0};

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (int64_t i = 0; i < tilingData_.K / PARALLEL_NUM; i++) {
        /*******************************乒***********************************************/
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        int64_t expandedSrcToDstRowIndexDb0 = 0; 
        if (tilingData_.dropPadMode == MODE_VALUE_0 || tilingData_.dropPadMode == MODE_VALUE_1) {
            expandedSrcToDstRowIndexDb0 = tokenIndex + PARALLEL_NUM * i * tilingData_.totalRowNum;
        } else if (tilingData_.dropPadMode == MODE_VALUE_2 || tilingData_.dropPadMode == MODE_VALUE_3) {
            expandedSrcToDstRowIndexDb0 = tokenIndex * tilingData_.K + PARALLEL_NUM * i;
        }
        int64_t expandedPermutedRowsIndexDb0 = gmExpandedSrcToDstRow_.GetValue(expandedSrcToDstRowIndexDb0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        
        int64_t biasIndexDb0 = 0;
        if constexpr (ISBIASEXIST) {
            biasIndexDb0 = expertForSourceRowLocal.GetValue(PARALLEL_NUM * i);
        }
        float scalesValDb0 = 1.0;
        if (tilingData_.scalesIsNull == 0) {
            scalesValDb0 = ScaleToFloat(scalesLocal.GetValue(PARALLEL_NUM * i));
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);

        /*******************************乓***********************************************/
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        int64_t expandedSrcToDstRowIndexDb1 = 0;
        if (tilingData_.dropPadMode == MODE_VALUE_0 || tilingData_.dropPadMode == MODE_VALUE_1) {
            expandedSrcToDstRowIndexDb1 = tokenIndex + (PARALLEL_NUM * i + 1) * tilingData_.totalRowNum;
        } else if (tilingData_.dropPadMode == MODE_VALUE_2 || tilingData_.dropPadMode == MODE_VALUE_3) {
            expandedSrcToDstRowIndexDb1 = tokenIndex * tilingData_.K + (PARALLEL_NUM * i + 1);
        }
        int64_t expandedPermutedRowsIndexDb1 = gmExpandedSrcToDstRow_.GetValue(expandedSrcToDstRowIndexDb1);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
        
        int64_t biasIndexDb1 = 0;
        if constexpr (ISBIASEXIST) {
            biasIndexDb1 = expertForSourceRowLocal.GetValue(PARALLEL_NUM * i + 1);
        }
        float scalesValDb1 = 1.0;
        if (tilingData_.scalesIsNull == 0) {
            scalesValDb1 = ScaleToFloat(scalesLocal.GetValue(PARALLEL_NUM * i + 1));
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);

        /*******************************乒***********************************************/
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        if constexpr (ISBIASEXIST) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(biasTmpUbDb0, gmBias_[biasIndexDb0 * tilingData_.H + bias], copyParams, padParams);
#endif
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        if (expandedPermutedRowsIndexDb0 != INVALID_ROW_INDEX) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(expandedPermutedTmpUbDb0, gmExpandedPermutedRows_[expandedPermutedRowsIndexDb0 * tilingData_.H + bias],
                copyParams, padParams);
#endif

        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        /*******************************乓***********************************************/
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
        if constexpr (ISBIASEXIST) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(biasTmpUbDb1, gmBias_[biasIndexDb1 * tilingData_.H + bias], copyParams, padParams);
#endif
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
        if (expandedPermutedRowsIndexDb1 != INVALID_ROW_INDEX) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(expandedPermutedTmpUbDb1, gmExpandedPermutedRows_[expandedPermutedRowsIndexDb1 * tilingData_.H + bias],
                copyParams, padParams);
#endif

        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        /*******************************乒***********************************************/
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (expandedPermutedRowsIndexDb0 != INVALID_ROW_INDEX) {
            Cast(expandedPermutedRowsCastUb0, expandedPermutedTmpUbDb0, RoundMode::CAST_NONE, dataLen);
        }
        if constexpr (ISBIASEXIST) {
            Cast(biasCastUb0, biasTmpUbDb0, RoundMode::CAST_NONE, dataLen);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        PipeBarrier<PIPE_V>();
        if (expandedPermutedRowsIndexDb0 == INVALID_ROW_INDEX && 
                    (tilingData_.dropPadMode == MODE_VALUE_1 || tilingData_.dropPadMode == MODE_VALUE_3)) {
            Duplicate(expandedPermutedRowsCastUb0, (float)0.0, dataLen);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (ISBIASEXIST) {
            Add(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, biasCastUb0, dataLen);
        } else {
            Adds(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, (float)0.0, dataLen);
        }
        PipeBarrier<PIPE_V>();
        if (!initFlag_) {
            Muls(skip1CastUb[0], expandedPermutedRowsCastUb0, scalesValDb0, dataLen);
            initFlag_ = true;
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        } else {
            Muls(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, scalesValDb0, dataLen);
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Add(skip1CastUb[0], skip1CastUb[0], expandedPermutedRowsCastUb0, dataLen);
        }

        /*******************************乓***********************************************/
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (expandedPermutedRowsIndexDb1 != INVALID_ROW_INDEX) {
            Cast(expandedPermutedRowsCastUb1, expandedPermutedTmpUbDb1, RoundMode::CAST_NONE, dataLen);
        }
        if constexpr (ISBIASEXIST) {
            Cast(biasCastUb1, biasTmpUbDb1, RoundMode::CAST_NONE, dataLen);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        PipeBarrier<PIPE_V>();
        if (expandedPermutedRowsIndexDb1 == INVALID_ROW_INDEX && 
                    (tilingData_.dropPadMode == MODE_VALUE_1 || tilingData_.dropPadMode == MODE_VALUE_3)) {
            Duplicate(expandedPermutedRowsCastUb1, (float)0.0, dataLen);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (ISBIASEXIST) {
            Add(expandedPermutedRowsCastUb1, expandedPermutedRowsCastUb1, biasCastUb1, dataLen);
        } else {
            Adds(expandedPermutedRowsCastUb1, expandedPermutedRowsCastUb1, (float)0.0, dataLen);
        }
        PipeBarrier<PIPE_V>();
        Muls(expandedPermutedRowsCastUb1, expandedPermutedRowsCastUb1, scalesValDb1, dataLen);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        PipeBarrier<PIPE_V>();
        Add(skip1CastUb[0], skip1CastUb[0], expandedPermutedRowsCastUb1, dataLen);
    }
    if (tilingData_.K % PARALLEL_NUM != 0) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        int64_t expandedSrcToDstRowIndexDb0 = 0; 
        if (tilingData_.dropPadMode == MODE_VALUE_0 || tilingData_.dropPadMode == MODE_VALUE_1) {
            expandedSrcToDstRowIndexDb0 = tokenIndex + (tilingData_.K - 1) * tilingData_.totalRowNum;
        } else if (tilingData_.dropPadMode == MODE_VALUE_2 || tilingData_.dropPadMode == MODE_VALUE_3) {

            expandedSrcToDstRowIndexDb0 = tokenIndex * tilingData_.K + (tilingData_.K - 1);
        }
        int64_t expandedPermutedRowsIndexDb0 = gmExpandedSrcToDstRow_.GetValue(expandedSrcToDstRowIndexDb0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        int64_t biasIndexDb0 = 0;
        if constexpr (ISBIASEXIST) {
            biasIndexDb0 = expertForSourceRowLocal.GetValue(tilingData_.K - 1);
        }
        float scalesValDb0 = 1.0;
        if (tilingData_.scalesIsNull == 0) {
            scalesValDb0 = ScaleToFloat(scalesLocal.GetValue(tilingData_.K - 1));
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);

        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        if constexpr (ISBIASEXIST) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(biasTmpUbDb0, gmBias_[biasIndexDb0 * tilingData_.H + bias], copyParams, padParams);
#endif
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        if (expandedPermutedRowsIndexDb0 != INVALID_ROW_INDEX) {
#ifndef __CCE_KT_TEST__
            DataCopyPad(expandedPermutedTmpUbDb0, gmExpandedPermutedRows_[expandedPermutedRowsIndexDb0 * tilingData_.H + bias],
                copyParams, padParams);
#endif

        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (expandedPermutedRowsIndexDb0 != INVALID_ROW_INDEX) {
            Cast(expandedPermutedRowsCastUb0, expandedPermutedTmpUbDb0, RoundMode::CAST_NONE, dataLen);
        }
        if constexpr (ISBIASEXIST) {
            Cast(biasCastUb0, biasTmpUbDb0, RoundMode::CAST_NONE, dataLen);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        PipeBarrier<PIPE_V>();
        if (expandedPermutedRowsIndexDb0 == INVALID_ROW_INDEX && 
                    (tilingData_.dropPadMode == MODE_VALUE_1 || tilingData_.dropPadMode == MODE_VALUE_3)) {
            Duplicate(expandedPermutedRowsCastUb0, (float)0.0, dataLen);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (ISBIASEXIST) {
            Add(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, biasCastUb0, dataLen);
        } else {
            Adds(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, (float)0.0, dataLen);
        }
        PipeBarrier<PIPE_V>();
        if (!initFlag_) {
            Muls(skip1CastUb[0], expandedPermutedRowsCastUb0, scalesValDb0, dataLen);
            initFlag_ = true;
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        } else {
            Muls(expandedPermutedRowsCastUb0, expandedPermutedRowsCastUb0, scalesValDb0, dataLen);
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Add(skip1CastUb[0], skip1CastUb[0], expandedPermutedRowsCastUb0, dataLen);
        }
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    PipeBarrier<PIPE_V>();
    if (tilingData_.roundRoutedBeforeSkip) {
        Cast(outLocal, skip1CastUb, RoundMode::CAST_RINT, dataLen);
        PipeBarrier<PIPE_V>();
        Cast(skip1CastUb, outLocal, RoundMode::CAST_NONE, dataLen);
        PipeBarrier<PIPE_V>();
        // Native scales the already-rounded BF16 routed result in-place,
        // creating another BF16 boundary before the shared-expert addition.
        Muls(skip1CastUb, skip1CastUb, 2.5f, dataLen);
        PipeBarrier<PIPE_V>();
        Cast(outLocal, skip1CastUb, RoundMode::CAST_RINT, dataLen);
        PipeBarrier<PIPE_V>();
        Cast(skip1CastUb, outLocal, RoundMode::CAST_NONE, dataLen);
        PipeBarrier<PIPE_V>();
        if (tilingData_.skip1IsNull == 0) {
            Cast(expandedPermutedRowsCastUb0, skip1Local, RoundMode::CAST_NONE, dataLen);
            PipeBarrier<PIPE_V>();
            Add(skip1CastUb, skip1CastUb, expandedPermutedRowsCastUb0, dataLen);
            PipeBarrier<PIPE_V>();
        }
        if (tilingData_.skip2IsNull == 0) {
            Add(skip1CastUb, skip1CastUb, skip2CastUb, dataLen);
            PipeBarrier<PIPE_V>();
        }
        Cast(outLocal, skip1CastUb, RoundMode::CAST_RINT, dataLen);
    } else {
        // BF16 activations use nearest-even rounding. Halfway weighted sums
        // must not be rounded away from zero on every decoder layer.
        Cast(outLocal, skip1CastUb, RoundMode::CAST_RINT, dataLen);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    outQueue_.EnQue(outLocal);

    if constexpr (ISBIASEXIST) {
        expertForSourceRowQueue_.FreeTensor(expertForSourceRowLocal);
    }
    if (tilingData_.scalesIsNull == 0) {
        scalesQueue_.FreeTensor(scalesLocal);
    }
    if (tilingData_.skip1IsNull == 0) {
        skip1Queue_.FreeTensor(skip1Local);
    }
    if (tilingData_.skip2IsNull == 0) {
        skip2Queue_.FreeTensor(skip2Local);
    }
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::CopyOut(int64_t nLoopIdx, int64_t bias, int64_t dataLen)
{
    const int64_t tokenInBuffer = tilingData_.nHParallelMode != 0 ? currentTokenIdx_ :
        nLoopIdx / (tilingData_.hSliceNum + 1);
    LocalTensor<T> outLocal = outQueue_.DeQue<T>();
    DataCopyParams copyParams{1, static_cast<uint16_t>(dataLen * sizeof(T)), 0, 0};
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#ifndef __CCE_KT_TEST__
    DataCopyPad(gmOut_[tokenInBuffer * tilingData_.H + bias], outLocal, copyParams);
#endif
    outQueue_.FreeTensor(outLocal);
}

template <typename T, typename ScaleT, const bool ISBIASEXIST>
__aicore__ inline void MoeFinalizeRoutingV2Bf16Cuth<T, ScaleT, ISBIASEXIST>::Process(uint16_t tileIdx)
{
    if (tileIdx >= tilingData_.usedCoreNum) {
        return;
    }
    if (tilingData_.nHParallelMode != 0) {
        const int64_t hSliceCount = tilingData_.hSliceNum + 1;
        const int64_t totalTaskCount = tilingData_.totalRowNum * hSliceCount;
        const int64_t tasksPerCore = totalTaskCount / tilingData_.usedCoreNum;
        const int64_t remainder = totalTaskCount % tilingData_.usedCoreNum;
        const int64_t taskCount = tasksPerCore + (tileIdx < remainder ? 1 : 0);
        const int64_t taskBegin = tileIdx * tasksPerCore + (tileIdx < remainder ? tileIdx : remainder);

        for (int64_t taskOffset = 0; taskOffset < taskCount; ++taskOffset) {
            const int64_t taskIndex = taskBegin + taskOffset;
            currentTokenIdx_ = taskIndex / hSliceCount;
            const int64_t hSliceIndex = taskIndex % hSliceCount;
            const bool isNormalH = hSliceIndex < tilingData_.hSliceNum;
            const int64_t bias = hSliceIndex * tilingData_.normalH;
            const int64_t dataLen = isNormalH ? tilingData_.normalH : tilingData_.unnormalH;
            const int64_t rightPaddingH = isNormalH ? rightPaddingNormalH_ : rightPaddingUnnormalH_;
            const bool isPadH = isNormalH ? isPadNormalH_ : isPadUnnormalH_;
            CopyIn(taskIndex, bias, dataLen, isPadH, rightPaddingH);
            Compute(taskIndex, bias, dataLen, isPadH, rightPaddingH, tileIdx);
            CopyOut(taskIndex, bias, dataLen);
        }
        return;
    }

    int64_t loopCount = tilingData_.normalCoreLoopNum;
    if ((tileIdx + 1) == tilingData_.usedCoreNum) {
        loopCount = tilingData_.tailCoreLoopNum;
    }

    for (int64_t n = 0; n < loopCount; n++) {
        // Full-hidden BS8 sets hSliceNum=0 (one pass over H). Do not evaluate
        // `n % hSliceNum` — that is modulo-by-zero when the slice fast path
        // is active; treat every loop as a single full-H token instead.
        bool isNormalH = false;
        int64_t bias = 0;
        int64_t dataLen = tilingData_.unnormalH;
        int64_t rightPaddingH = rightPaddingUnnormalH_;
        int64_t isPadH = isPadUnnormalH_;
        if (tilingData_.hSliceNum > 0) {
            isNormalH = (n + 1) % (tilingData_.hSliceNum + 1) != 0;
            bias = isNormalH ? (n % tilingData_.hSliceNum) * tilingData_.normalH
                             : tilingData_.hSliceNum * tilingData_.normalH;
            dataLen = isNormalH ? tilingData_.normalH : tilingData_.unnormalH;
            rightPaddingH = isNormalH ? rightPaddingNormalH_ : rightPaddingUnnormalH_;
            isPadH = isNormalH ? isPadNormalH_ : isPadUnnormalH_;
        }
        CopyIn(n, bias, dataLen, isPadH, rightPaddingH);
        Compute(n, bias, dataLen, isPadH, rightPaddingH, tileIdx);
        CopyOut(n, bias, dataLen);
    }
}

}  // namespace MoeFinalizeRoutingV2
#endif  // MOE_FINALIZE_ROUTING_V2_BF16_CUTH
