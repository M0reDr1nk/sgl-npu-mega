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
 * \file swiglu_group_quant_tiling_base.h
 * \brief
 */

#ifndef SWIGLU_GROUP_QUANT_TILING_BASE_H
#define SWIGLU_GROUP_QUANT_TILING_BASE_H

#include <cstdint>

struct SwigluGroupQuantTilingData {
    int64_t bs = 0;
    int64_t d = 0;
    int64_t splitD = 0;
    int64_t scaleCol = 0;
    int64_t rowOfFormerBlock = 0;
    int64_t rowOfTailBlock = 0;
    int64_t rowLoopOfFormerBlock = 0;
    int64_t rowLoopOfTailBlock = 0;
    int64_t rowFactor = 0;
    int64_t tailRowFactorOfFormerBlock = 0;
    int64_t tailRowFactorOfTailBlock = 0;
    int64_t dLoop = 0;
    int64_t dFactor = 0;
    int64_t tailDFactor = 0;
    int64_t roundScale = 0;
    int64_t outputOrigin = 0;
    float clampLimit = 0.0;
    int64_t hasClampLimit = 0;
    int64_t g = 0;           // numGroups: number of experts (for expert-based tiling)
    int64_t ubSize = 0;
    int64_t gLoop = 0;       // loops to copy groupList from GM to UB
    int64_t gFactor = 0;     // groupList elements per copy iteration (aligned to 32B/8B=4)
    int64_t tailGFactor = 0; // tail element count for last copy iteration
    int64_t coreNum = 0;     // numGroups for expert-based tiling
    int64_t expertTileCount = 1;
};

#endif // SWIGLU_GROUP_QUANT_TILING_BASE_H
