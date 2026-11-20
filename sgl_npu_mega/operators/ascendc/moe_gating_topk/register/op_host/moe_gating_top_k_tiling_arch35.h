/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file moe_gating_top_k_tiling_arch35.cpp
 * \brief
 */

#include "moe_gating_top_k_tiling.h"
#include <string>

const static uint64_t MOE_GATING_TOP_K_REGBASE_TILING_KEY = 10000;
const static int64_t TILINGKEY_INT32_INT64_SUFFIX = 1;
const static int64_t TILINGKEY_INT32_INT32_SUFFIX = 2;
const static int64_t TILINGKEY_INT64_INT64_SUFFIX = 3;
const static int64_t TILINGKEY_INT64_INT32_SUFFIX = 4;

const static int64_t GROUP_SELECT_MODE_MAX = 0;
const static int64_t GROUP_SELECT_MODE_SUM = 1;
const static int64_t RENORM_NO = 0;
const static int64_t RENORM_L1 = 1;
const static int64_t NORM_TYPE_SOFTMAX = 0;
const static int64_t NORM_TYPE_SIGMOID = 1;
const static int64_t NORM_TYPE_SOFTPLUS = 2;
const static int64_t OUT_FLAG_FALSE = 0;
const static int64_t OUT_FLAG_TRUE = 1;
const static size_t X_INPUT_DIMS = 2;
const static size_t BIAS_INPUT_DIMS = 1;
const static size_t Y_OUTPUT_DIMS = 2;
const static size_t EXPERT_IDX_OUTPUY_DIMS = 2;
const static size_t OUT_OUTPUT_DIMS = 2;
const static int64_t MAX_EXPERT_COUNT = 2048;
const static int64_t MAX_K_FOR_HASH = 64;

const static int64_t X_INPUT_INDEX = 0;
const static int64_t BIAS_INPUT_INDEX = 1;
const static int64_t INPUT_IDS_INPUT_INDEX = 2;
const static int64_t TID_TO_EID_INPUT_INDEX = 3;
const static int64_t Y_OUTPUT_INDEX = 0;
const static int64_t EXPERT_IDX_OUTPUT_INDEX = 1;
const static int64_t OUT_OUTPUT_INDEX = 2;
const static int64_t K_ATTR_INDEX = 0;
const static int64_t K_GROUP_ATTR_INDEX = 1;
const static int64_t GROUP_COUNT_ATTR_INDEX = 2;
const static int64_t GROUP_SELECT_MODE_ATTR_INDEX = 3;
const static int64_t RENORM_ATTR_INDEX = 4;
const static int64_t MRGSORT_SIZE = 4;
const static int64_t NORM_TYPE_ATTR_INDEX = 5;
const static int64_t OUT_FLAG_ATTR_INDEX = 6;
const static int64_t ROUTED_SCALING_FACTOR_ATTR_INDEX = 7;
const static int64_t EPS_ATTR_INDEX = 8;
const static int64_t DEFAULT_WORKSPACE_SIZE = static_cast<int64_t>(16 * 1024 * 1024); // 预留16M空间
const static float ROUTED_SCALING_FACTOR = 2.5;
const static float EPS = 1e-20;
constexpr int32_t MIN_FP32 = 0xFF800000;
constexpr int64_t ONE_REPEAT_SORT_NUM = 32;
constexpr int64_t BLOCK_BYTES = 32;

constexpr int64_t MERGE_LIST_TWO = 2;
constexpr int64_t MERGE_LIST_THREE = 3;
constexpr int64_t MERGE_LIST_FOUR = 4;

constexpr int64_t MERGE_LIST_IDX_TWO = 2;
constexpr int64_t MERGE_LIST_IDX_THREE = 3;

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

MoeGatingTopKRegbaseTilingData DoOpTiling(int64_t row, int64_t col, int64_t k, int64_t addBias, int64_t kGroup, int64_t groupCount, int64_t groupSelectMode, int64_t renorm, int64_t normType, int64_t outFlag, int64_t hashFlag, int64_t coreNum)
{
    MoeGatingTopKRegbaseTilingData tilingData;
    int64_t perCoreRows = CeilDiv(row, coreNum);
    int64_t needCoreNum = 1;
    if (perCoreRows > 0){
        needCoreNum = CeilDiv(row, perCoreRows);
    }
    int64_t lastCoreRows = row % perCoreRows == 0 ? perCoreRows : row % perCoreRows;
    int64_t expertCount = col;
    bool isSimplifiedPath = (kGroup == groupCount || groupCount == expertCount);
    if (isSimplifiedPath) {
        kGroup = 1;
        groupCount = 1;
    }

    int64_t vmsCount = 0;
    if (kGroup > MRGSORT_SIZE) {
        int64_t index = MRGSORT_SIZE;
        while (index < kGroup) {
            index = index * MRGSORT_SIZE;
            vmsCount++;
        }
    }
    int64_t perGroupExpertCount = expertCount / groupCount;
    int64_t groupExpertCountAlign = CeilAlign(perGroupExpertCount, 32L);

    tilingData.needCoreNum = needCoreNum;
    tilingData.rowCount = row;
    tilingData.perCoreRowCount = perCoreRows;
    tilingData.lastCoreRowCount = lastCoreRows;
    tilingData.expertCount = expertCount;
    tilingData.addBias = addBias;
    tilingData.k = k;
    tilingData.kGroup = kGroup;
    tilingData.groupCount = groupCount;
    tilingData.perGroupExpertCount = perGroupExpertCount;
    tilingData.perGroupExpertCountAlign = groupExpertCountAlign;
    tilingData.groupSelectMode = groupSelectMode;
    tilingData.renorm = renorm;
    tilingData.normType = normType;
    tilingData.outFlag = outFlag;
    tilingData.vmsCount = vmsCount;
    tilingData.routedScalingFactor = ROUTED_SCALING_FACTOR;
    tilingData.eps = EPS;
    tilingData.hashFlag = hashFlag;
    return tilingData;
}
