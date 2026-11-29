/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "swiglu_forward_tiling.h"
#include "swiglu_forward_backward_common_tiling.h"
#include "ge_error_codes.h"
#include "logger.h"

namespace TileOps {
uint32_t SwiGluForwardTiling(std::vector<int64_t> inShape, void* inData, void* outData, void* groupList,
                             const uint32_t dataType, SwiGluForwardTilingData& tilingData, const uint32_t tileCount,
                             const uint32_t dim)
{
    uint32_t totalCore = tileCount;
    uint32_t ubSize = 192 * 1024;

    if (totalCore >= MAX_CORE_NUMBER || ubSize <= UB_RESERVED_BUFF) {
        PK_ERR("Error: too many cores!");
        return ge::GRAPH_FAILED;
    }
    int32_t inDim = dim;
    if (inDim < 0) {
        inDim += static_cast<int32_t>(inShape.size());
    }

    // 將shape轉化為二維
    // 仅仅需要这个函数计算得到rowLen和colLen
    if (!SetTotalShape<SwiGluForwardTilingData*>(inShape, inDim, &tilingData)) {
        printf("Error: SetTotalShape!");
        return ge::GRAPH_FAILED;
    }

    // 计算每核处理的数据情况
    // 无法使用静态的方法计算每个Tile包含多少行
    // 设计新的计算逻辑迁移至Kernel计算内部
    // tilingData.rowLenPerTile = null;
    tilingData.colLenPerTile = tilingData.colLen;
    tilingData.tileNumPerLine = CeilDiv(tilingData.colLen, tilingData.colLenPerTile);

    // 处理每核内的循环情况
    bool isGrad = false;  // 正向
    // 仅仅需要由这个函数计算得到basicDataPerLine和basicDataPerRow
    // 针对basicRowLen按照UB的大小进行计算，而非rowLenPerTile和UB大小的最小值
    bool isSuccess = CalDataPerLoop<SwiGluForwardTilingData*>(ubSize, dataType, &tilingData, isGrad);
    if (!isSuccess) {
        printf("Error: CalDataPerLoop!");
        return ge::GRAPH_FAILED;
    }
    printf("2 tilingData->rowLen %d, tilingData->colLen %d\n", tilingData.rowLen, tilingData.colLen);
    tilingData.dataType = dataType;
    return 0;
}
}  // namespace TileOps