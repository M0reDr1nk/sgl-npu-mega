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
 * \file moe_token_unpermute_tiling.cpp
 * \brief
 */
#include "moe_token_unpermute_tiling.h"
#include "common/types.h"
#include <cstdio>

namespace TileOps {

static const int64_t WORKSPACE_SIZE_V2 = 16 * 1024 * 1024;

static inline int64_t AlignN(const int64_t x, const int64_t N)
{
    return (x + N - 1) & ~(N - 1);
}

// Returns the byte size of a given blade::DType.  Replaces the former hand-rolled
// GetLengthByType() which redefined its own DataType enum — we now use the
// unified blade::DType + blade::dtype_size() from common/types.h.
static inline int64_t DtypeSize(blade::DType dtype)
{
    return static_cast<int64_t>(blade::dtype_size(dtype));
}

static inline int64_t safeMod(const int64_t a, const int64_t b)
{
    return b == 0 ? 0 : a % b;
}

static inline int64_t safeDiv(const int64_t a, const int64_t b)
{
    return b == 0 ? 0 : a / b;
}

static inline bool isFloatDtype(const int64_t inputDtypeSize)
{
    return inputDtypeSize == DtypeSize(blade::DType::F32);
}

/*
 * 计算hidden_size=1所需要的Btye
 */
static inline int64_t ComputeUnitHSpace(const int64_t inputDtypeSize, const int64_t bufferNum)
{
    int64_t castNum = isFloatDtype(inputDtypeSize) ? 0 : CAST_NUM;
    return inputDtypeSize * (QUE_NUM + bufferNum - 1) + FLOAT_DATA_SIZE * castNum;
}

static inline int64_t ComputeMaxHiddenSize(MoeTokenUnpermuteParam& param, int64_t bufferNum)
{
    // sorted_indices和probs的预留空间；topK_num为最大值512时，至少需要5120 Btye。
    const int64_t reserveSpace = 5120;
    int64_t maxHiddenSize =
        safeDiv((param.core.maxCoreMemery - reserveSpace), ComputeUnitHSpace(param.input.tokensDtypeSize, bufferNum));

    return AlignN(maxHiddenSize - ALIGN_512, ALIGN_512);
}

static inline void Init(MoeTokenUnpermuteInputShapes &inputs,
    MoeTokenUnpermuteInputDtypes &dtypes, const int64_t topK,
    const int64_t maxCoreNum, const int64_t ubSize,
    MoeTokenUnpermuteParam& param)
{
    param.core.maxCoreNum = maxCoreNum;
    param.core.maxCoreMemery = ubSize;

    auto &tokensShape = inputs.tokensShape;
    auto &sortedIndicesShape = inputs.sortedIndicesShape;
    auto &probsShape = inputs.probsShape;

    auto tokensDtype = dtypes.tokensDtype;
    auto indicesDtype = dtypes.sortedIndicesDtype;
    auto probsDtype = dtypes.probsDtype;

    param.input.tokensDtypeSize = DtypeSize(tokensDtype);
    param.input.indicesDtypeSize = DtypeSize(indicesDtype);
    param.input.numOutTokens = tokensShape[0]; // numOutTokens根据tokens第0维获取；
    param.input.hiddenSize = tokensShape[1];
    param.input.totalLength = sortedIndicesShape[0]; // tokens可能存在numOutTokens，因此totalLength从sortedIndices获取。
    if (!probsShape.empty()) {
        param.input.probsDtypeSize = DtypeSize(probsDtype);
        param.input.haveProbs = true;
        param.input.tokensNum = probsShape[0];
        param.input.topK = probsShape[1];
    } else {
        param.input.probsDtypeSize = DtypeSize(probsDtype);
        param.input.topK = topK == -1 ? 1 : topK;
        param.input.tokensNum = safeDiv(param.input.totalLength, param.input.topK);
    }
}

static void SetCoreNum(MoeTokenUnpermuteParam& param)
{
    if (param.input.tokensNum < param.core.maxCoreNum) {
        param.core.usedCoreNum = param.input.tokensNum;
    } else {
        param.core.usedCoreNum = param.core.maxCoreNum;
    }
}

static inline void TilingHiddenSize(MoeTokenUnpermuteParam& param)
{
    int64_t maxHiddenSize = ComputeMaxHiddenSize(param, MIN_BUFFER_NUM);
    if (AlignN(param.input.hiddenSize, ALIGN_512) <= maxHiddenSize) {
        param.hiddenTiling.length = param.input.hiddenSize;
        param.hiddenTiling.remain = 0;
        param.hiddenTiling.num = 1;
    } else {
        param.hiddenTiling.length = maxHiddenSize;
        param.hiddenTiling.remain = safeMod(param.input.hiddenSize, maxHiddenSize);
        param.hiddenTiling.num = safeDiv(param.input.hiddenSize, maxHiddenSize);
    }
}

static inline void SetBufferNum(MoeTokenUnpermuteParam& param)
{
    const int64_t maxBufferNum = 4;
    int64_t bufferNum = maxBufferNum;
    while (bufferNum > MIN_BUFFER_NUM && param.hiddenTiling.length > ComputeMaxHiddenSize(param, bufferNum)) {
        bufferNum--;
    }
    param.core.bufferNum = bufferNum;
}

static inline void ComputeRemainMemerySpace(MoeTokenUnpermuteParam& param)
{
    param.core.remainMemerySpace =
        param.core.maxCoreMemery - AlignN(param.hiddenTiling.length, ALIGN_512) *
                                       ComputeUnitHSpace(param.input.tokensDtypeSize, param.core.bufferNum);
    param.core.remainMemerySpace -= ALIGN_256;
}

static inline void TilingToken(MoeTokenUnpermuteParam& param)
{
    param.tokenPerCore.length = safeDiv(param.input.tokensNum, param.core.usedCoreNum);
    param.tokenPerCore.num = param.core.usedCoreNum;
    param.tokenPerCore.remain = safeMod(param.input.tokensNum, param.core.usedCoreNum);

    int64_t unitTokenSpace = param.input.indicesDtypeSize;
    if (param.input.haveProbs) {
        unitTokenSpace += param.input.probsDtypeSize;
        if (!isFloatDtype(param.input.probsDtypeSize)) {
            unitTokenSpace += sizeof(float);
        }
    }

    int64_t probIndiceSpace = param.tokenPerCore.length * param.input.topK * unitTokenSpace;

    if (param.core.remainMemerySpace >= probIndiceSpace) {
        param.tokenTiling.length = param.tokenPerCore.length;
        param.tokenTiling.remain = 0;
        param.tokenTiling.num = 1;
    } else {
        int64_t maxTokenSize = safeDiv(param.core.remainMemerySpace, (param.input.topK * unitTokenSpace));
        param.tokenTiling.length = maxTokenSize;
        param.tokenTiling.remain = safeMod(param.tokenPerCore.length, maxTokenSize);
        param.tokenTiling.num = safeDiv(param.tokenPerCore.length, maxTokenSize);
    }
}

/*
  tilingKey计算规则
  第0位：
    0表示probs为None，1表示prob非None。
  第1-2位:
    00 表示bfloat16数据类型;
    01 表示float16数据类型;
    10 表示float32数据类型。
  第3-4位（mix位，probs与与permuted_tokens数据类型不一致时生效）：
    00 表示probs不存在，或probs与permuted_tokens数据类型保持一致;
    01 表示probs数据类型为bfloat16数据类型;
    10 表示probs数据类型为float16数据类型;
    11 表示probs数据类型为float32数据类型。
 */
static inline void SetTilingKey(MoeTokenUnpermuteInputDtypes &dtypes, MoeTokenUnpermuteParam& param)
{
    auto permuted_tokens_dtype = dtypes.tokensDtype;
    if (permuted_tokens_dtype == blade::DType::FP16) {
        param.core.tilingKey += TILINGKEY_FLOAT16;
    } else if (permuted_tokens_dtype == blade::DType::F32) {
        param.core.tilingKey += TILINGKEY_FLOAT;
    }
    if (param.input.haveProbs) {
        // 存在probs
        param.core.tilingKey += TILINGKEY_PROBS;
        auto probs_dtype = dtypes.probsDtype;
        if (permuted_tokens_dtype != probs_dtype) {
            // 支持混合精度类型
            if (probs_dtype == blade::DType::BF16) {
                param.core.tilingKey += TILINGKEY_MIX_BF16;
            } else if (probs_dtype == blade::DType::FP16) {
                param.core.tilingKey += TILINGKEY_MIX_FP16;
            } else if (probs_dtype == blade::DType::F32) {
                param.core.tilingKey += TILINGKEY_MIX_FP32;
            }
        }
    }
}

static inline void SetTilingData(MoeTokenUnpermuteTilingData &tilingData, const MoeTokenUnpermuteParam& param)
{
    tilingData.hidden_size = param.input.hiddenSize;
    tilingData.top_k = param.input.topK;
    tilingData.num_out_tokens = param.input.numOutTokens;
    tilingData.hidden_splited_length = param.hiddenTiling.length;
    tilingData.hidden_splited_num = param.hiddenTiling.num;
    tilingData.hidden_splited_remain = param.hiddenTiling.remain;
    tilingData.tokens_core_length = param.tokenPerCore.length;
    tilingData.tokens_core_remain = param.tokenPerCore.remain;
    tilingData.tokens_splited_length = param.tokenTiling.length;
    tilingData.tokens_splited_remain = param.tokenTiling.remain;
    tilingData.tokens_splited_num = param.tokenTiling.num;
    tilingData.buffer_num = param.core.bufferNum;
    tilingData.usedCoreNum = param.core.usedCoreNum;
}

static inline void DebugPrint(const MoeTokenUnpermuteParam& param)
{
    printf(">>>>>>>>>>>>>>> Start to print MoeTokenUnpermute tiling data <<<<<<<<<<<<<<<<\n");
    printf("coreNum: %ld\n", param.core.usedCoreNum);
    printf("maxCoreMemery: %ld\n", param.core.maxCoreMemery);
    printf("maxCoreNum: %ld\n", param.core.maxCoreNum);
    printf("remainMemerySpace: %ld\n", param.core.remainMemerySpace);
    printf("tilingKey: %ld\n", param.core.tilingKey);
    printf("bufferNum: %ld\n", param.core.bufferNum);

    printf("totalLength: %ld\n", param.input.totalLength);
    printf("tokensNum: %ld\n", param.input.tokensNum);
    printf("topK: %ld\n", param.input.topK);
    printf("hiddenSize: %ld\n", param.input.hiddenSize);
    printf("haveProbs: %d\n", param.input.haveProbs);
    printf("tokensDtypeSize: %ld\n", param.input.tokensDtypeSize);
    printf("indicesDtypeSize: %ld\n", param.input.indicesDtypeSize);
    printf("probsDtypeSize: %ld\n", param.input.probsDtypeSize);
    printf("numOutTokens: %ld\n", param.input.numOutTokens);

    printf("hiddenTilingParam.length: %ld\n", param.hiddenTiling.length);
    printf("hiddenTilingParam.num: %ld\n", param.hiddenTiling.num);
    printf("hiddenTilingParam.remain: %ld\n", param.hiddenTiling.remain);

    printf("tokenTilingParam.length: %ld\n", param.tokenTiling.length);
    printf("tokenTilingParam.num: %ld\n", param.tokenTiling.num);
    printf("tokenTilingParam.remain: %ld\n", param.tokenTiling.remain);

    printf("tokenPerCore.length: %ld\n", param.tokenPerCore.length);
    printf("tokenPerCore.num: %ld\n", param.tokenPerCore.num);
    printf("tokenPerCore.remain: %ld\n", param.tokenPerCore.remain);

    printf(">>>>>>>>>>>>>>> Print MoeTokenUnpermute tiling data end <<<<<<<<<<<<<<<<\n");
}

GraphStatus Tiling4MoeTokenUnpermute(
    MoeTokenUnpermuteInputShapes &inputs,
    MoeTokenUnpermuteInputDtypes &dtypes,
    MoeTokenUnpermuteTilingData &tilingData,
    int64_t maxCoreNum,
    int64_t ubSize,
    int64_t topK)
{
    MoeTokenUnpermuteParam param;

    Init(inputs, dtypes, topK, maxCoreNum, ubSize, param);
    SetCoreNum(param);
    TilingHiddenSize(param);
    SetBufferNum(param);
    ComputeRemainMemerySpace(param);
    TilingToken(param);
    SetTilingKey(dtypes, param);
    SetTilingData(tilingData, param);
    // DebugPrint(param);

    tilingData.workSpaceSize = WORKSPACE_SIZE_V2;
    tilingData.tilingKey = param.core.tilingKey;
    return GraphStatus::GRAPH_SUCCESS;
}

}  // namespace TileOps
