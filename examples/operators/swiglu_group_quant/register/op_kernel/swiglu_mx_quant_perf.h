/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_mx_quant_perf.h
 * \brief
 */

#ifndef SWIGLU_MX_QUANT_PERF_H
#define SWIGLU_MX_QUANT_PERF_H

#include "kernel_operator.h"
#include "swiglu_group_quant_base.h"
using FP8E4M3 = fp8_e4m3fn_t;
using FP8E8M0 = fp8_e8m0_t;

namespace SwigluGroupQuant {
using namespace AscendC;
template <typename T0, typename T1, typename T2, bool outputOrigin>
class SwigluMxQuantPerf {
public:
    __aicore__ inline SwigluMxQuantPerf() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                GM_ADDR yOrigin, const SwigluGroupQuantTilingData* tilingDataPtr,
                                TPipe* pipePtr, uint16_t tileIdx, uint16_t tileNum)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;

        xGm.SetGlobalBuffer((__gm__ T0*)x);
        yGm.SetGlobalBuffer((__gm__ T1*)y);
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);

        pipe->InitBufPool(tBufPool, tilingData->ubSize);

        // Expert-based tiling: set up groupList GM buffer.
        // tileIdx = expert index, usedCoreNums = numGroups (stored in tilingData->g).
        if (groupIndex != nullptr) {
            hasGroupIndex_ = true;
            groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
        }
        usedCoreNums = tilingData->g;

        if (weight != nullptr) {
            hasWeight_ = true;
            weightGm.SetGlobalBuffer((__gm__ float*)weight);
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<float>(tilingData->rowFactor) * sizeof(float));
        }
        if constexpr (outputOrigin) {
            yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
            tBufPool.InitBuffer(yOriginQue, DOUBLE_BUFFER_NUM,
                                tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        }

        tBufPool.InitBuffer(x0Que, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        tBufPool.InitBuffer(x1Que, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T0>(tilingData->dFactor) * sizeof(T0));
        tBufPool.InitBuffer(yQue, DOUBLE_BUFFER_NUM,
                            tilingData->rowFactor * RoundUp<T1>(tilingData->dFactor) * sizeof(T1));
        // scale 在ub内连续写，拷出时采用Compact模式进行搬出
        int64_t scaleColNum = CeilDiv(tilingData->dFactor, PER_MX_FP16);
        tBufPool.InitBuffer(scaleQue, DOUBLE_BUFFER_NUM, RoundUp<T2>(tilingData->rowFactor * scaleColNum) * sizeof(T2));

        tBufPool.InitBuffer(yFp32Buf, tilingData->rowFactor * RoundUp<float>(tilingData->dFactor) * sizeof(float));
        tBufPool.InitBuffer(invScaleBuf, tilingData->rowFactor *
                                             RoundUp<float>(CeilDiv(tilingData->dFactor, BLOCK_SIZE / sizeof(float))) *
                                             sizeof(float));

        yFp32Local = yFp32Buf.template Get<float>();
        invScaleLocal = invScaleBuf.template Get<float>();

        hasClampLimit_ = (tilingData->hasClampLimit == 1);
        hasRoundScale_ = (tilingData->roundScale == 1);
        clampLimit_ = tilingData->clampLimit;
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void Process(uint16_t tileIdx, uint16_t tileNum)
    {
        if (tileIdx >= usedCoreNums) {
            return;
        }

        // Expert-based tiling: tileIdx = expert index.
        // Read per-expert row range from groupList (cumsum array).
        int64_t expertIdx = static_cast<int64_t>(tileIdx);
        int64_t startRow = 0;
        int64_t rowOfExpert = 0;
        if (hasGroupIndex_) {
            int64_t endRow = 0;
            if (expertIdx == 0) {
                endRow = groupIndexGm.GetValue(0);
            } else {
                startRow = groupIndexGm.GetValue(expertIdx - 1);
                endRow = groupIndexGm.GetValue(expertIdx);
            }
            rowOfExpert = endRow - startRow;
        } else {
            // Fallback: no groupList, process all rows as a single block
            rowOfExpert = tilingData->bs;
        }

        if (rowOfExpert <= 0) {
            return;  // Empty expert, skip
        }

        // Compute per-expert loop parameters
        int64_t rowLoopOfExpert = CeilDiv(rowOfExpert, tilingData->rowFactor);
        int64_t tailRowFactorOfExpert = (rowOfExpert % tilingData->rowFactor == 0)
            ? tilingData->rowFactor
            : (rowOfExpert % tilingData->rowFactor);

        // Base offsets use startRow (expert's row offset in the concatenated tensor)
        int64_t x0GmBaseOffset = startRow * tilingData->d;
        int64_t x1GmBaseOffset = x0GmBaseOffset + tilingData->splitD;
        int64_t yGmBaseOffset = startRow * tilingData->splitD;
        int64_t scaleGmBaseOffset = startRow * tilingData->scaleCol;
        int64_t weightGmBaseOffset = startRow;

        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowLoopOfExpert; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowLoopOfExpert - 1) ? tailRowFactorOfExpert : tilingData->rowFactor;
            // copy in weight
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<float>();
                CopyIn(weightGm[weightGmBaseOffset + rowOuterIdx * tilingData->rowFactor], weightLocal, 1,
                       curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<float>();
            }

            for (int64_t dLoopIdx = 0; dLoopIdx < tilingData->dLoop; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData->dLoop - 1) ? tilingData->tailDFactor :
                                                                           tilingData->dFactor;
                int64_t scaleDFactor = CeilDiv(curDFactor, PER_MX_FP16);
                int64_t xBaseOffset = rowOuterIdx * tilingData->rowFactor * tilingData->d +
                                      dLoopIdx * tilingData->dFactor;
                x0Local = x0Que.template AllocTensor<T0>();
                CopyIn(xGm[x0GmBaseOffset + xBaseOffset], x0Local, curRowFactor, curDFactor,
                       tilingData->d - curDFactor);
                x0Que.template EnQue(x0Local);
                x0Local = x0Que.template DeQue<T0>();

                x1Local = x1Que.template AllocTensor<T0>();
                CopyIn(xGm[x1GmBaseOffset + xBaseOffset], x1Local, curRowFactor, curDFactor,
                       tilingData->d - curDFactor);
                x1Que.template EnQue(x1Local);
                x1Local = x1Que.template DeQue<T0>();

                if constexpr (outputOrigin) {
                    yOriginLocal = yOriginQue.template AllocTensor<T0>();
                }

                yLocal = yQue.template AllocTensor<T1>();
                scaleLocal = scaleQue.template AllocTensor<T2>();
                if (hasClampLimit_) {
                    if (hasWeight_) {
                        VFProcessSwigluMxFp8InvScale<T0, T1, true, outputOrigin, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    } else {
                        VFProcessSwigluMxFp8InvScale<T0, T1, true, outputOrigin, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    }
                } else {
                    if (hasWeight_) {
                        VFProcessSwigluMxFp8InvScale<T0, T1, false, outputOrigin, true>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    } else {
                        VFProcessSwigluMxFp8InvScale<T0, T1, false, outputOrigin, false>(
                            yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(), invScaleLocal,
                            x0Local, x1Local, weightLocal, clampLimit_, curRowFactor, curDFactor);
                    }
                }

                if constexpr (outputOrigin && IsSameType<T0, bfloat16_t>::value &&
                              IsSameType<T1, fp8_e4m3fn_t>::value) {
                    // Native routed MLP quantizes the BF16 result of SwiGLU,
                    // not the internal FP32 accumulator.  Reuse the scratch
                    // backing invScaleLocal for max exponent and reciprocal
                    // scale, then overwrite the preliminary fused scale/y.
                    uint32_t scaleColAlign = RoundUp<uint16_t>(
                        CeilDiv(curDFactor, MX_BLOCK_SIZE_MXFP4));
                    LocalTensor<uint16_t> ocpScratch =
                        invScaleLocal.template ReinterpretCast<uint16_t>();
                    LocalTensor<uint16_t> maxExpLocal = ocpScratch[0];
                    LocalTensor<uint16_t> halfScaleLocal =
                        ocpScratch[curRowFactor * scaleColAlign];
                    LocalTensor<uint16_t> mxScaleLocal =
                        scaleLocal.template ReinterpretCast<uint16_t>();

                    VFComputeMaxExpMXFP4<T0>(
                        yOriginLocal, maxExpLocal, curRowFactor, curDFactor);
                    VFComputeScaleMXFP4(
                        maxExpLocal, mxScaleLocal, halfScaleLocal,
                        curRowFactor, curDFactor,
                        LOWER_BOUND_OF_MAX_EXP_FOR_E4M3);
                    VFComputeDataMXFP8OCP<T0, T1>(
                        yOriginLocal, halfScaleLocal, yLocal,
                        curRowFactor, curDFactor);
                } else {
                    VFProcessSwigluMxFp8Quant<T1>(
                        yLocal, yFp32Local, invScaleLocal,
                        curRowFactor, curDFactor);
                }

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T1>();
                CopyOut(yLocal,
                        yGm[yGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                            dLoopIdx * tilingData->dFactor],
                        curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yQue.template FreeTensor(yLocal);

                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                CopyOut<T2, AscendC::PaddingMode::Compact>(
                    scaleLocal,
                    scaleGm[scaleGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->scaleCol +
                            dLoopIdx * CeilDiv(tilingData->dFactor, PER_MX_FP16)],
                    curRowFactor, scaleDFactor, tilingData->scaleCol - scaleDFactor);
                scaleQue.template FreeTensor(scaleLocal);

                // copy yOrigin to gm
                if constexpr (outputOrigin) {
                    int64_t yOriginGmBaseOffset = startRow * tilingData->splitD;
                    yOriginQue.template EnQue(yOriginLocal);
                    yOriginLocal = yOriginQue.template DeQue<T0>();
                    CopyOut(yOriginLocal,
                            yOriginGm[yOriginGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->splitD +
                                      dLoopIdx * tilingData->dFactor],
                            curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                    yOriginQue.template FreeTensor(yOriginLocal);
                }
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

private:
    TPipe* pipe;
    const SwigluGroupQuantTilingData* tilingData;
    GlobalTensor<T0> xGm;
    GlobalTensor<T1> yGm;
    GlobalTensor<T2> scaleGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<T0> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> x0Que;
    TQue<QuePosition::VECIN, 1> x1Que;
    TQue<QuePosition::VECOUT, 1> yQue;
    TQue<QuePosition::VECOUT, 1> scaleQue;
    TQue<QuePosition::VECIN, 1> weightQue;
    TQue<QuePosition::VECOUT, 1> yOriginQue;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TBuf<QuePosition::VECCALC> yFp32Buf;
    TBuf<QuePosition::VECCALC> invScaleBuf;
    TBufPool<QuePosition::VECCALC, 12> tBufPool;

    LocalTensor<T0> x0Local;
    LocalTensor<T0> x1Local;
    LocalTensor<T1> yLocal;
    LocalTensor<T2> scaleLocal;
    LocalTensor<float> weightLocal;
    LocalTensor<T0> yOriginLocal;
    LocalTensor<float> yFp32Local;
    LocalTensor<float> invScaleLocal;

    LocalTensor<int64_t> groupIndexLocal;
    LocalTensor<int64_t> groupSumLocal;

    float clampLimit_ = 448.0f;
    bool hasWeight_ = false;
    bool hasRoundScale_ = false;
    bool hasClampLimit_ = false;

    bool hasGroupIndex_ = false;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t usedCoreNums = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
};
} // namespace SwigluGroupQuant

#endif
