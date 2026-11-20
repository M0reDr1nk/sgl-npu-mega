/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_OPS_MOEGATINGTOPKSOFTMAX_TILING_DATA_H
#define ASCEND_OPS_MOEGATINGTOPKSOFTMAX_TILING_DATA_H
#define TILING_DATA_FIELD_DEF(x, y) x y

#include <cstdint>

struct MoeGatingTopKSoftmaxPerfTilingData {
    TILING_DATA_FIELD_DEF(uint32_t, tilingKey);
    TILING_DATA_FIELD_DEF(uint32_t, row);
    TILING_DATA_FIELD_DEF(uint32_t, col);
    TILING_DATA_FIELD_DEF(uint32_t, colBytesAlign);
    TILING_DATA_FIELD_DEF(uint32_t, colAlign);
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, kAlign);
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);
    TILING_DATA_FIELD_DEF(uint32_t, blockFormer);
    TILING_DATA_FIELD_DEF(uint32_t, blockTail);
    TILING_DATA_FIELD_DEF(uint32_t, ubLoopOfFormerBlock);
    TILING_DATA_FIELD_DEF(uint32_t, ubLoopOfTailBlock);
    TILING_DATA_FIELD_DEF(uint32_t, ubFormer);
    TILING_DATA_FIELD_DEF(uint32_t, ubTailOfFormerBlock);
    TILING_DATA_FIELD_DEF(uint32_t, ubTailOfTailBlock);
    TILING_DATA_FIELD_DEF(uint32_t, topKValuesMask);
    TILING_DATA_FIELD_DEF(uint32_t, topKIndicesMask);
    TILING_DATA_FIELD_DEF(uint32_t, bufferElemSize);
};

struct MoeGatingTopKSoftmaxPerfParamsHost {
    void* in0;
    void* out0;
    void* out1;
    void* out2;
    MoeGatingTopKSoftmaxPerfTilingData tilingData;
};
#endif // ASCEND_OPS_MOEGATINGTOPKSOFTMAX_TILING_DATA_H