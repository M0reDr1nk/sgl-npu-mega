/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_OPS_GATHER_V2_TILING_DATA_H
#define ASCEND_OPS_GATHER_V2_TILING_DATA_H

#include <cstdint>

enum DATA_TYPE{
    TENSOR_DTYPE_FLOAT16 = 0,
    TENSOR_DTYPE_BF16 = 1,
    TENSOR_DTYPE_FLOAT = 2,
};

namespace TileOps {
struct GatherV2TilingData {
    int32_t needCoreNum;
    int64_t batchSize; 
    int64_t outerSize;  
    int64_t gatherDimSize;  
    int64_t gatherSize;  
    int64_t innerSize;  
    int64_t xSize;  
    int64_t indicesSize;  
    int64_t ySize;
    bool negativeIndexSupport;
    int64_t perCoreElements;
    int64_t lastCoreElements;
    int64_t maxElement;
    int64_t indiceUbSize;
    int64_t dtypeSize;
    int64_t supportOutOfBoundIndex;
    int64_t indicesDtypeSize;
};
}
#endif // ASCEND_OPS_SWIGLU_TILING_DATA_H
