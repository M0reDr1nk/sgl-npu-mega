/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/moe_gating_top_k_softmax_tiling_def.h"
#include "moe_gating_topk_softmax.h"
using namespace AscendC;
using namespace MoeGatingTopKSoftmax;

#define MOE_GATING_TOP_K_SOFTMAX_PERF_IMPL(INPUT_TYPE, COL_RANGE)                                  \
  do {                                                                                             \
    MoeGatingTopKSoftmaxPerf<INPUT_TYPE, COL_RANGE> op;                                    \
    op.Init(inp1, nullptr, out1, out2, out3, i, j, &tiling);              \
    op.Process(&tiling);                                                                        \
  } while (0)

extern "C" __attribute__((noinline)) __aicore__ void moe_gating_topk_softmax_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t i = sysArgs->blockIdx;
    const uint16_t j = sysArgs->blockDim;

    // ios: input/output tensor pointers
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR inp1 = reinterpret_cast<GM_ADDR>(args_ptr[0]);  // gating input
    GM_ADDR out1 = reinterpret_cast<GM_ADDR>(args_ptr[1]);  // out output
    GM_ADDR out2 = reinterpret_cast<GM_ADDR>(args_ptr[2]);  // indicesOut output
    GM_ADDR out3 = reinterpret_cast<GM_ADDR>(args_ptr[3]);  // sourceRowsOut output

    // args: tiling data
    __gm__ MoeGatingTopKSoftmaxPerfTilingData* params = (__gm__ MoeGatingTopKSoftmaxPerfTilingData*) args;
    MoeGatingTopKSoftmaxPerfTilingData tiling;
    tiling.tilingKey = params->tilingKey;
    tiling.row = params->row;
    tiling.col = params->col;
    tiling.colBytesAlign = params->colBytesAlign;
    tiling.colAlign = params->colAlign;
    tiling.k = params->k;
    tiling.kAlign = params->kAlign;
    tiling.blockNum = params->blockNum;
    tiling.blockFormer = params->blockFormer;
    tiling.blockTail = params->blockTail;
    tiling.ubLoopOfFormerBlock = params->ubLoopOfFormerBlock;
    tiling.ubLoopOfTailBlock = params->ubLoopOfTailBlock;
    tiling.ubFormer = params->ubFormer;
    tiling.ubTailOfFormerBlock = params->ubTailOfFormerBlock;
    tiling.ubTailOfTailBlock = params->ubTailOfTailBlock;
    tiling.topKValuesMask = params->topKValuesMask;
    tiling.topKIndicesMask = params->topKIndicesMask;
    tiling.bufferElemSize = params->bufferElemSize;

    MOE_GATING_TOP_K_SOFTMAX_PERF_IMPL(bfloat16_t, ColRangeEnum::BIGGER_THAN_64);
}

extern "C" __global__ __aicore__ void moe_gating_topk_softmax(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_gating_topk_softmax_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
