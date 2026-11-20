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

#include "../op_host/moe_sort_expertidx_and_token_count_tiling.h"
#include "kernel_operator.h"

namespace MoeSortExpertIdxAndTokenCount {
using namespace AscendC;
using namespace TileOps;
constexpr int64_t SPLIT_N = 0;
constexpr int64_t SPLIT_K = 1;
constexpr float MIN_FP32 = -3.4e38;
constexpr int64_t ONE_REPEAT_SORT_NUM = 32;
constexpr int64_t ONE_REPEAT_COMPARE_NUM = 64;
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t INT32_ONE_BLOCK_NUM = 8;

constexpr int64_t ASSIST_NUM = 256;
constexpr int64_t ASSIST_INDEX_NUM = 32;

constexpr int64_t MERGE_LIST_TWO = 2;
constexpr int64_t MERGE_LIST_THREE = 3;
constexpr int64_t MERGE_LIST_FOUR = 4;

constexpr int64_t MERGE_LIST_IDX_TWO = 2;
constexpr int64_t MERGE_LIST_IDX_THREE = 3;

// 一个scale块元素数量为64个，即1个scale块对应64个x的元素
constexpr int64_t SCALE_BLOCK_SIZE = 64LL;
// scale的第三维度大小
constexpr int64_t SCALE_THIRD_DIM_SIZE = 2LL;
// scale与x的对应系数为32
constexpr int64_t SCALE_FACTOR_WITH_X = 32LL;

constexpr int64_t GATHER_OUT_BUFFER_NUM = 2;

constexpr int64_t SIMT_THREAD_NUM = 2048;
constexpr int8_t OVERFLOW_MODE_CTRL = 60;

constexpr int64_t GATHER = 0;
constexpr int64_t SCATTER = 1;

// INT4对称量化scale分母，使用2^(n-1)-1=7而非8；
// 对称量化范围[-7,7]保证每对正负值有对称编码，-8(1000)编码不会被使用。
constexpr float DYNAMIC_QUANT_INT4_SYM_SCALE = 7.0f;
constexpr uint32_t MAX_VALUE_NUM = 8;
constexpr int64_t DROPLESS_MODE = 0LL;
constexpr int64_t DROP_PAD_MODE = 1LL;
constexpr int64_t EXPERT_ID_VALUE_NUM = 2LL;

constexpr uint16_t FLOAT_REG_TENSOR_LENGTH = VECTOR_REG_WIDTH / sizeof(float);
constexpr float HIFLOAT8_MAX_VALUE = 32768.0f;

// fp32指数位偏移
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;

// MX量化一个块的元素数量为32个，即1个scale对应32个x的元素
constexpr int64_t MX_BLOCK_SIZE = 32LL;
// 一个VL放多少fp32->fp8的元素个数，即按fp32算的一个VL能放几个元素
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64LL;
// fp16中指数部分Mask，同时也表示bf16的INF值
constexpr uint16_t FP16_EMASK_AND_INF_VAL = 0x7c00;
// bf16中指数部分Mask，同时也表示bf16的INF值
constexpr uint16_t BF16_EMASK_AND_INF_VAL = 0x7f80;
// fp32中指数部分Mask，同时也表示fp32的INF值
constexpr uint32_t FP32_EMASK_AND_INF_VAL = 0x7f800000;
// bfloat16的nan值（与inf值不同）
constexpr uint16_t BF16_NAN_VAL = 0x7f81;
// 对于x的目标类型为e2m1的maxExp来说，最小的maxExp应该是多少
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E2M1 = 0x0100;
// 对于x的目标类型为e5m2的maxExp来说，最小的maxExp应该是多少
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E5M2 = 0x0780;
// 对于x的目标类型为e4m3的maxExp来说，最小的maxExp应该是多少
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E4M3 = 0x0400;
// e8m0的inf/nan值（按定义应该是nan值）
constexpr uint16_t FP8_E8M0_NAN_VAL = 0x00ff;
// e8m0的极小值，用于写0
constexpr uint16_t FP8_E8M0_SPECIAL_MIN = 0x0040;
// 异常值：负0
constexpr int32_t NEG_ZERO = 0x80000000;
// bf16指数位的偏移位数
constexpr int16_t BF16_EXP_SHR_BITS = 7;
// fp32指数位的偏移位数
constexpr int16_t FP32_EXP_SHR_BITS = 23;
// 用于计算halfScale=BF16_EXP_INVSUB-sharedExp，得到的halfScale就是1/realScale，可以用于量化xQuant=x*halfScale
constexpr uint16_t BF16_EXP_INVSUB = 0x7f00;
constexpr uint16_t NEW_MANTISSA = 0x0008;
constexpr int64_t EXERPT_TOKENS_COUNT = 1;
constexpr int64_t EXERPT_TOKENS_KEY_VALUE = 2;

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

template <typename T1, typename T2>
__aicore__ inline T1 CeilAlign(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

template <typename T1, typename T2>
__aicore__ inline T1 CeilDiv(T1 x, T2 y)
{
    if (y != 0 && x != 0) {
        const T1 quotient = x / y;
        return (x % y != 0 && ((x ^ y) >= 0)) ? (quotient + 1) : quotient;
    }

    return x;
}

template <HardEvent event>
__aicore__ inline void SetWaitFlag(HardEvent evt)
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

/**
 * Get the block size of unified buffer in bytes
 */
__aicore__ inline constexpr uint32_t GetUbBlockSize()
{
    return 32U;
}

/**
 * Get the size of vector registers in bytes
 */
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}

__aicore__ inline void InitTilingData(const __gm__ uint8_t *tiling, MoeSortExpertIdxAndTokenCountTilingData *const_data) {
     const __gm__ MoeSortExpertIdxAndTokenCountTilingData *src = (const __gm__ MoeSortExpertIdxAndTokenCountTilingData *)tiling;
     const_data->coreNum = src->coreNum;
     const_data->n = src->n;
     const_data->k = src->k;
     const_data->cols = src->cols;
     const_data->tilingkey = src->tilingkey;
     const_data->expertEnd = src->expertEnd;
     const_data->expertStart = src->expertStart;
     const_data->actualExpertNum = src->actualExpertNum;
     const_data->expertNum = src->expertNum;
     const_data->expertTokensNumType = src->expertTokensNumType;
     const_data->expertTokensNumFlag = src->expertTokensNumFlag;
     const_data->dropPadMode = src->dropPadMode;
     const_data->rowIdxType = src->rowIdxType;
     const_data->quantMode = src->quantMode;
     const_data->isInputScale = src->isInputScale;
     const_data->isInputOffset = src->isInputOffset;
     const_data->gatherFirstFullload = src->gatherFirstFullload;
     const_data->activeNum = src->activeNum;
     const_data->expertCapacity = src->expertCapacity; 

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

     const_data->expertTokensCountParamsOp.needCoreNum = src->expertTokensCountParamsOp.needCoreNum;
     const_data->expertTokensCountParamsOp.perCoreElements = src->expertTokensCountParamsOp.perCoreElements;
     const_data->expertTokensCountParamsOp.lastCoreElements = src->expertTokensCountParamsOp.lastCoreElements;
     const_data->expertTokensCountParamsOp.perCoreLoops = src->expertTokensCountParamsOp.perCoreLoops;
     const_data->expertTokensCountParamsOp.perCorePerLoopElements = src->expertTokensCountParamsOp.perCorePerLoopElements;
     const_data->expertTokensCountParamsOp.perCoreLastLoopElements = src->expertTokensCountParamsOp.perCoreLastLoopElements;
     const_data->expertTokensCountParamsOp.lastCoreLoops = src->expertTokensCountParamsOp.lastCoreLoops;
     const_data->expertTokensCountParamsOp.lastCorePerLoopElements = src->expertTokensCountParamsOp.lastCorePerLoopElements;
     const_data->expertTokensCountParamsOp.lastCoreLastLoopElements = src->expertTokensCountParamsOp.lastCoreLastLoopElements;

     const_data->enableMoeSortHistogram = src->enableMoeSortHistogram;
     const_data->enableMoeSortVecCumsum = src->enableMoeSortVecCumsum;
 }
} // namespace MoeSortExpertIdxAndTokenCount
#endif // MOE_COMMON_H
