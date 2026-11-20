/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file moe_common.h
 * \brief
 */
#ifndef MOE_COMMON_H
#define MOE_COMMON_H

#include "../op_host/moe_init_routing_tiling.h"
#include "kernel_operator.h"

namespace MoeInitRouting {
using namespace AscendC;
using namespace TileOps;
constexpr int64_t SPLIT_N = 0;
constexpr int64_t SPLIT_K = 1;
constexpr float MIN_FP32 = -3.4e38;
constexpr int64_t ONE_REPEAT_SORT_NUM = 32;
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t INT32_ONE_BLOCK_NUM = 8;

constexpr int64_t ASSIST_NUM = 256;
constexpr int64_t ASSIST_INDEX_NUM = 32;

constexpr int64_t MERGE_LIST_TWO = 2;
constexpr int64_t MERGE_LIST_THREE = 3;
constexpr int64_t MERGE_LIST_FOUR = 4;

constexpr int64_t MERGE_LIST_IDX_TWO = 2;
constexpr int64_t MERGE_LIST_IDX_THREE = 3;

const __gm__ int32_t assist[256] = {
    0,  0, 0, 0, 0, 0, 0, 0, 1,  0, 0, 0, 0, 0, 0, 0, 2,  0, 0, 0, 0, 0, 0, 0, 3,  0, 0, 0, 0, 0, 0, 0,
    4,  0, 0, 0, 0, 0, 0, 0, 5,  0, 0, 0, 0, 0, 0, 0, 6,  0, 0, 0, 0, 0, 0, 0, 7,  0, 0, 0, 0, 0, 0, 0,
    8,  0, 0, 0, 0, 0, 0, 0, 9,  0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0,
    12, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0,
    16, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0,
    20, 0, 0, 0, 0, 0, 0, 0, 21, 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 23, 0, 0, 0, 0, 0, 0, 0,
    24, 0, 0, 0, 0, 0, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 0, 0, 0,
    28, 0, 0, 0, 0, 0, 0, 0, 29, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 31, 0, 0, 0, 0, 0, 0, 0};

__aicore__ inline int64_t Ceil(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int64_t Align(int64_t elementNum, int64_t bytes)
{
    if (bytes == 0) {
        return 0;
    }
    return (elementNum * bytes + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES / bytes;
}

__aicore__ inline int64_t AlignBytes(int64_t elementNum, int64_t bytes)
{
    return (elementNum * bytes + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
}

template <typename T> __aicore__ inline T Min(T a, T b)
{
    return a > b ? b : a;
}

template <typename T> __aicore__ inline T Max(T a, T b)
{
    return a < b ? b : a;
}

__aicore__ inline void InitTilingData(const __gm__ uint8_t *tiling, MoeInitRoutingTilingData *const_data) {
     const __gm__ MoeInitRoutingTilingData *src = (const __gm__ MoeInitRoutingTilingData *)tiling;
     const_data->coreNum = src->coreNum;
     const_data->n = src->n;
     const_data->k = src->k;
     const_data->cols = src->cols;
     const_data->tilingkey = src->tilingkey;

     // VBSComputeTilingData
     const_data->vbsComputeParamsOp.needCoreNum = src->vbsComputeParamsOp.needCoreNum;
     const_data->vbsComputeParamsOp.perCoreElements = src->vbsComputeParamsOp.perCoreElements;
     const_data->vbsComputeParamsOp.perCoreLoops = src->vbsComputeParamsOp.perCoreLoops;
     const_data->vbsComputeParamsOp.perCorePerLoopElements = src->vbsComputeParamsOp.perCorePerLoopElements;
     const_data->vbsComputeParamsOp.perCoreLastLoopElements = src->vbsComputeParamsOp.perCoreLastLoopElements;
     const_data->vbsComputeParamsOp.lastCoreElements = src->vbsComputeParamsOp.lastCoreElements;
     const_data->vbsComputeParamsOp.lastCoreLoops = src->vbsComputeParamsOp.lastCoreLoops;
     const_data->vbsComputeParamsOp.lastCorePerLoopElements = src->vbsComputeParamsOp.lastCorePerLoopElements;
     const_data->vbsComputeParamsOp.lastCoreLastLoopElements = src->vbsComputeParamsOp.lastCoreLastLoopElements;
     const_data->vbsComputeParamsOp.oneLoopMaxElements = src->vbsComputeParamsOp.oneLoopMaxElements;

     // VMSMiddleComputeTilingData
     const_data->vmsMiddleComputeParamsOp.needCoreNum = src->vmsMiddleComputeParamsOp.needCoreNum;

     // SortOutComputeTilingData
     const_data->sortOutComputeParamsOp.oneLoopMaxElements = src->sortOutComputeParamsOp.oneLoopMaxElements;

     // GatherOutComputeTilingData srcToDstComputeParamsOp
     const_data->srcToDstComputeParamsOp.needCoreNum = src->srcToDstComputeParamsOp.needCoreNum;
     const_data->srcToDstComputeParamsOp.activateRows = src->srcToDstComputeParamsOp.activateRows;
     const_data->srcToDstComputeParamsOp.perCoreRows = src->srcToDstComputeParamsOp.perCoreRows;
     const_data->srcToDstComputeParamsOp.perCoreK = src->srcToDstComputeParamsOp.perCoreK;
     const_data->srcToDstComputeParamsOp.perCorePerLoopK = src->srcToDstComputeParamsOp.perCorePerLoopK;
     const_data->srcToDstComputeParamsOp.perCoreLastLoopK = src->srcToDstComputeParamsOp.perCoreLastLoopK;
     const_data->srcToDstComputeParamsOp.perCorePerLoopRows = src->srcToDstComputeParamsOp.perCorePerLoopRows;
     const_data->srcToDstComputeParamsOp.perCoreLastLoopRows = src->srcToDstComputeParamsOp.perCoreLastLoopRows;
     const_data->srcToDstComputeParamsOp.lastCoreRows = src->srcToDstComputeParamsOp.lastCoreRows;
     const_data->srcToDstComputeParamsOp.lastCoreK = src->srcToDstComputeParamsOp.lastCoreK;
     const_data->srcToDstComputeParamsOp.lastCorePerLoopK = src->srcToDstComputeParamsOp.lastCorePerLoopK;
     const_data->srcToDstComputeParamsOp.lastCoreLastLoopK = src->srcToDstComputeParamsOp.lastCoreLastLoopK;
     const_data->srcToDstComputeParamsOp.lastCorePerLoopRows = src->srcToDstComputeParamsOp.lastCorePerLoopRows;
     const_data->srcToDstComputeParamsOp.lastCoreLastLoopRows = src->srcToDstComputeParamsOp.lastCoreLastLoopRows;
     const_data->srcToDstComputeParamsOp.maxColsOneLoop = src->srcToDstComputeParamsOp.maxColsOneLoop;
     const_data->srcToDstComputeParamsOp.splitFlag = src->srcToDstComputeParamsOp.splitFlag;

     // GatherOutComputeTilingData gatherOutComputeParamsOp
     const_data->gatherOutComputeParamsOp.needCoreNum = src->gatherOutComputeParamsOp.needCoreNum;
     const_data->gatherOutComputeParamsOp.activateRows = src->gatherOutComputeParamsOp.activateRows;
     const_data->gatherOutComputeParamsOp.perCoreRows = src->gatherOutComputeParamsOp.perCoreRows;
     const_data->gatherOutComputeParamsOp.perCoreK = src->gatherOutComputeParamsOp.perCoreK;
     const_data->gatherOutComputeParamsOp.perCorePerLoopK = src->gatherOutComputeParamsOp.perCorePerLoopK;
     const_data->gatherOutComputeParamsOp.perCoreLastLoopK = src->gatherOutComputeParamsOp.perCoreLastLoopK;
     const_data->gatherOutComputeParamsOp.perCorePerLoopRows = src->gatherOutComputeParamsOp.perCorePerLoopRows;
     const_data->gatherOutComputeParamsOp.perCoreLastLoopRows = src->gatherOutComputeParamsOp.perCoreLastLoopRows;
     const_data->gatherOutComputeParamsOp.lastCoreRows = src->gatherOutComputeParamsOp.lastCoreRows;
     const_data->gatherOutComputeParamsOp.lastCoreK = src->gatherOutComputeParamsOp.lastCoreK;
     const_data->gatherOutComputeParamsOp.lastCorePerLoopK = src->gatherOutComputeParamsOp.lastCorePerLoopK;
     const_data->gatherOutComputeParamsOp.lastCoreLastLoopK = src->gatherOutComputeParamsOp.lastCoreLastLoopK;
     const_data->gatherOutComputeParamsOp.lastCorePerLoopRows = src->gatherOutComputeParamsOp.lastCorePerLoopRows;
     const_data->gatherOutComputeParamsOp.lastCoreLastLoopRows = src->gatherOutComputeParamsOp.lastCoreLastLoopRows;
     const_data->gatherOutComputeParamsOp.maxColsOneLoop = src->gatherOutComputeParamsOp.maxColsOneLoop;
     const_data->gatherOutComputeParamsOp.splitFlag = src->gatherOutComputeParamsOp.splitFlag;
 }
} // namespace MoeInitRouting
#endif // MOE_COMMON_H