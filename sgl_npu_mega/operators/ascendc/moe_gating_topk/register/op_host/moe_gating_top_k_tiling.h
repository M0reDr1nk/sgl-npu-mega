/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_OPS_MOEGATINGTOPK_TILING_DATA_H
#define ASCEND_OPS_MOEGATINGTOPK_TILING_DATA_H
#define TILING_DATA_FIELD_DEF(x, y) x y

#include <cstdint>

struct MoeGatingTopKRegbaseTilingData {
    TILING_DATA_FIELD_DEF(int64_t, needCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, rowCount);
    TILING_DATA_FIELD_DEF(int64_t, perCoreRowCount);
    TILING_DATA_FIELD_DEF(int64_t, lastCoreRowCount);
    TILING_DATA_FIELD_DEF(int64_t, expertCount);
    TILING_DATA_FIELD_DEF(int64_t, addBias);
    TILING_DATA_FIELD_DEF(int64_t, k);
    TILING_DATA_FIELD_DEF(int64_t, kGroup);
    TILING_DATA_FIELD_DEF(int64_t, groupCount);
    TILING_DATA_FIELD_DEF(int64_t, perGroupExpertCount);
    TILING_DATA_FIELD_DEF(int64_t, perGroupExpertCountAlign);
    TILING_DATA_FIELD_DEF(int64_t, groupSelectMode);
    TILING_DATA_FIELD_DEF(int64_t, renorm);
    TILING_DATA_FIELD_DEF(int64_t, normType);
    TILING_DATA_FIELD_DEF(int64_t, outFlag);
    TILING_DATA_FIELD_DEF(int64_t, vmsCount);
    TILING_DATA_FIELD_DEF(float, routedScalingFactor);
    TILING_DATA_FIELD_DEF(float, eps);
    TILING_DATA_FIELD_DEF(bool, hashFlag);
};

#endif // ASCEND_OPS_MOEGATINGTOPK_TILING_DATA_H
