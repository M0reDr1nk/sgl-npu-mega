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
 * \file swiglu_group_quant_hifp8_tiling.h
 * \brief
 */

#ifndef SWIGLU_GROUP_QUANT_HIFP8_TILING_H
#define SWIGLU_GROUP_QUANT_HIFP8_TILING_H

#include "swiglu_group_quant_tiling_base.h"

constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t PER_BLOCK_FP16 = 128;
constexpr int64_t PER_MX_FP16 = 32;
constexpr int64_t MX_QUANT = 1;
constexpr int64_t REPEAT_SIZE = 256;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t FP8_BYTES = 1;
constexpr int64_t B16_BYTES = 2;
constexpr int64_t B32_BYTES = 4;
constexpr int64_t FP8_ALIGN_NUM = BLOCK_SIZE / FP8_BYTES;
constexpr int64_t B16_ALIGN_NUM = BLOCK_SIZE / B16_BYTES;
constexpr int64_t B32_ALIGN_NUM = BLOCK_SIZE / B32_BYTES;
constexpr float DEFAULT_CLAMP_LIMIT = -1.0f;

template <typename T1, typename T2>
static inline T1 CeilAlign(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

template <typename T1, typename T2>
static inline T1 CeilDiv(T1 x, T2 y)
{
    if (y != 0 && x != 0) {
        const T1 quotient = x / y;
        return (x % y != 0 && ((x ^ y) >= 0)) ? (quotient + 1) : quotient;
    }

    return x;
}

template <typename T1, typename T2>
static inline T1 RoundUp(T1 x, T2 y)
{ return CeilDiv(x, y) * y; }

int64_t AddWeightSize(int64_t totalSize, int64_t rowFactor, int64_t hasWeight)
{
    return hasWeight ? totalSize + RoundUp(rowFactor, B32_ALIGN_NUM) * B32_BYTES * DOUBLE_BUFFER : totalSize;
}

int64_t AddYOriginSize(int64_t totalSize, int64_t rowFactor, int64_t dFactor, int64_t outputOrigin)
{
    int64_t yOriginSize = rowFactor * RoundUp(dFactor, B16_ALIGN_NUM) * B16_BYTES * DOUBLE_BUFFER;
    return outputOrigin ? totalSize + yOriginSize : totalSize;
}

int64_t CalcMxQuantTotalSize(int64_t rowFactor, int64_t dFactor, int64_t splitFactor, int64_t outputOrigin, int64_t hasWeight)
{
    int64_t tryScaleCol = CeilDiv(dFactor, splitFactor); // 8/32 = 1
    int64_t x0Size = rowFactor * RoundUp(dFactor, B16_ALIGN_NUM) * B16_BYTES * DOUBLE_BUFFER;
    int64_t x1Size = rowFactor * RoundUp(dFactor, B16_ALIGN_NUM) * B16_BYTES * DOUBLE_BUFFER;
    int64_t ySize = rowFactor * RoundUp(dFactor, FP8_ALIGN_NUM) * FP8_BYTES * DOUBLE_BUFFER;
    int64_t scaleSize = RoundUp(rowFactor * tryScaleCol, FP8_ALIGN_NUM) * FP8_BYTES * DOUBLE_BUFFER;
    int64_t yFp32Size = rowFactor * RoundUp(dFactor, B32_ALIGN_NUM) * B32_BYTES;
    int64_t invScaleSize = rowFactor * RoundUp(CeilDiv(dFactor, B32_ALIGN_NUM), B32_ALIGN_NUM) * B32_BYTES;
    int64_t totalSize = x0Size + x1Size + ySize + scaleSize + yFp32Size + invScaleSize;
    totalSize = AddWeightSize(totalSize, rowFactor, hasWeight);
    return AddYOriginSize(totalSize, rowFactor, dFactor, outputOrigin);
}

void SetFullDTiling(SwigluGroupQuantTilingData &tilingData)
{
    tilingData.dLoop = 1;
    tilingData.dFactor = tilingData.splitD;
    tilingData.tailDFactor = tilingData.dFactor;
}

void SetSplitDTiling(int64_t splitFactor, SwigluGroupQuantTilingData &tilingData)
{
    tilingData.scaleCol = CeilDiv(tilingData.splitD, splitFactor);
    tilingData.dLoop = CeilDiv(tilingData.splitD, tilingData.dFactor);
    tilingData.tailDFactor = tilingData.splitD % tilingData.dFactor == 0 ? tilingData.dFactor : tilingData.splitD % tilingData.dFactor;
}

void SetRowLoopTiling(SwigluGroupQuantTilingData &tilingData)
{
    tilingData.rowLoopOfFormerBlock = CeilDiv(tilingData.rowOfFormerBlock, tilingData.rowFactor);
    tilingData.rowLoopOfTailBlock = CeilDiv(tilingData.rowOfTailBlock, tilingData.rowFactor);
    tilingData.tailRowFactorOfFormerBlock = tilingData.rowOfFormerBlock % tilingData.rowFactor == 0 ? tilingData.rowFactor : tilingData.rowOfFormerBlock % tilingData.rowFactor;
    tilingData.tailRowFactorOfTailBlock = tilingData.rowOfTailBlock % tilingData.rowFactor == 0 ? tilingData.rowFactor : tilingData.rowOfTailBlock % tilingData.rowFactor;
}

void CalcDAndRowFactorTiling(int64_t dStep, int64_t ubSize, int64_t splitFactor, int64_t hasWeight, SwigluGroupQuantTilingData &tilingData)
{
    if (CalcMxQuantTotalSize(tilingData.rowFactor, tilingData.dFactor, splitFactor, tilingData.outputOrigin, hasWeight) <= static_cast<int64_t>(ubSize)) {
        SetFullDTiling(tilingData);
    } else {
        int64_t base = 1;
        int64_t maxBase = CeilDiv(tilingData.splitD, dStep);
        tilingData.dFactor = dStep;
        while (base <= maxBase) {
            int64_t tryDFactor = base * dStep;
            if (tryDFactor > tilingData.splitD) {
                tryDFactor = tilingData.splitD;
            }
            if (CalcMxQuantTotalSize(tilingData.rowFactor, tryDFactor, splitFactor, tilingData.outputOrigin, hasWeight) > static_cast<int64_t>(ubSize)) {
                break;
            }
            tilingData.dFactor = tryDFactor;
            if (tryDFactor == tilingData.splitD) {
                break;
            }
            base++;
        }
        SetSplitDTiling(splitFactor, tilingData);
    }

    if (tilingData.dFactor == tilingData.splitD) {
        int64_t lo = 1;
        int64_t hi = tilingData.rowOfFormerBlock;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo + 1) / 2;
            if (CalcMxQuantTotalSize(mid, tilingData.dFactor, splitFactor, tilingData.outputOrigin, hasWeight) <= static_cast<int64_t>(ubSize)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        tilingData.rowFactor = lo;
    }

    SetRowLoopTiling(tilingData);
}

SwigluGroupQuantTilingData DoOpTiling(int64_t row, int64_t col, int64_t hasWeight, float clampLimit, int64_t ubSize, int64_t quantMode, int64_t coreNum, int64_t numGroups)
{
    SwigluGroupQuantTilingData tilingData;
    int64_t minRowPerCore = 1;
    int64_t splitD = col / 2;
    int64_t splitFactor = quantMode == MX_QUANT ? PER_MX_FP16 : PER_BLOCK_FP16; // 32
    // For expert-based tiling: each expert is one tile, so we use numGroups as the
    // tile count. The kernel reads per-expert row ranges from groupList at runtime.
    int64_t usedCoreNum = numGroups;
    // rowOfFormerBlock is used as the upper bound for rowFactor binary search.
    // Use total row count since any single expert may have up to all rows.
    int64_t rowOfFormerBlock = row;
    int64_t rowOfTailBlock = row;
    int64_t rowFactor = std::min(rowOfFormerBlock, minRowPerCore);
    int64_t dStep = REPEAT_SIZE / B16_BYTES;
    int64_t rowLoopOfFormerBlock = CeilDiv(rowOfFormerBlock, rowFactor);
    int64_t rowLoopOfTailBlock = CeilDiv(rowOfTailBlock, rowFactor);

    tilingData.bs = row;
    tilingData.d = col;
    tilingData.splitD = splitD;
    tilingData.scaleCol = CeilDiv(tilingData.splitD, splitFactor);
    tilingData.rowOfFormerBlock = rowOfFormerBlock;
    tilingData.rowOfTailBlock = rowOfTailBlock;
    tilingData.rowLoopOfFormerBlock = rowLoopOfFormerBlock;
    tilingData.rowLoopOfTailBlock = rowLoopOfTailBlock;
    tilingData.rowFactor = rowFactor;
    tilingData.roundScale = 1;
    // The schema always exposes yOrigin and the A5 kernel writes it. Include
    // its queue in the UB calculation so row/dimension tiling remains valid.
    tilingData.outputOrigin = 1;
    CalcDAndRowFactorTiling(dStep, ubSize, splitFactor, hasWeight, tilingData);
    tilingData.clampLimit = clampLimit;
    tilingData.hasClampLimit = 0;
    // Expert-based tiling: g = numGroups (number of experts)
    tilingData.g = numGroups;
    tilingData.ubSize = ubSize;
    // gLoop/gFactor/tailGFactor: params for copying groupList from GM to UB
    // Each int64_t is 8 bytes; align to 32 bytes => 4 elements per block
    constexpr int64_t G_ALIGN = BLOCK_SIZE / B32_BYTES; // 32/4 = 8, but int64=8B => 32/8=4
    tilingData.gFactor = std::max(G_ALIGN, static_cast<int64_t>(4));
    tilingData.gLoop = CeilDiv(numGroups, tilingData.gFactor);
    tilingData.tailGFactor = (numGroups % tilingData.gFactor == 0)
        ? tilingData.gFactor
        : (numGroups % tilingData.gFactor);
    tilingData.coreNum = usedCoreNum;
    return tilingData;
}

#endif // SWIGLU_GROUP_QUANT_HIFP8_TILING_H
