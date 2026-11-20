/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_OP_GATHER_V2_TILING_H
#define ASCEND_OP_GATHER_V2_TILING_H
#include "tiling_data.h"
#include <vector>

namespace TileOps {
    int GatherV2Tiling(std::vector<int64_t> inShape, void *inData, void *indices, void *axis, void *outData, void *workspace, const uint32_t dataType,
                           GatherV2TilingData &tilingData, const uint32_t tileCount, const uint32_t dim);
} // namespace TileOps
#endif // ASCEND_OP_SWIGLU_TILING_H
