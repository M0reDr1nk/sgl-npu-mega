/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_OP_SWIGLU_TILING_H
#define ASCEND_OP_SWIGLU_TILING_H

#include <cstdint>
#include <vector>

namespace TileOps {

enum DATA_TYPE {
    TENSOR_DTYPE_FLOAT16 = 0,
    TENSOR_DTYPE_BF16 = 1,
    TENSOR_DTYPE_FLOAT = 2,
};

struct SwiGluForwardTilingData {
    uint32_t rowLen;  // 行数
    uint32_t colLen;  // 列数, 输入x的一半
    uint32_t rowLenPerTile;  // 每Tile处理行数
    uint32_t colLenPerTile;  // 每Tile处理列数
    uint32_t tileNumPerLine;  // 用于一行多Tile处理情况，处理每行的核数
    uint16_t basicRowLen;  // 每次计算的行数
    uint16_t basicColLen;  // 每次计算的列数，是32B对齐
    uint16_t dataType;
};

uint32_t SwiGluForwardTiling(std::vector<int64_t> inShape, void* inData, void* outData, void* groupList,
                             const uint32_t dataType, SwiGluForwardTilingData& tilingData, const uint32_t tileCount,
                             const uint32_t dim);
}  // namespace TileOps
#endif  // ASCEND_OP_SWIGLU_TILING_H
