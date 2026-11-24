/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_token_unpermute.cpp
 * \brief
 */
#include "pk_kernel_args.h"
#include "moe_token_unpermute.h"
#include "kernel_operator.h"
#include "../op_host/moe_token_unpermute_tiling.h"

using namespace TileOps;

// Tiling key constants - must match the tiling key computation in op_host/moe_token_unpermute_tiling.cpp
// Key = probs_flag + dtype_flag + mix_flag
// probs_flag: 0 (no probs) or 1 (has probs)
// dtype_flag: 0 (BF16), 2 (FP16), 4 (FP32)
// mix_flag (when probs dtype differs from tokens dtype): 8 (BF16), 16 (FP16), 24 (FP32)
#define TILING_KEY_BF16_NOPROB    0
#define TILING_KEY_BF16_PROB      1
#define TILING_KEY_FP16_NOPROB    2
#define TILING_KEY_FP16_PROB      3
#define TILING_KEY_FP32_NOPROB    4
#define TILING_KEY_FP32_PROB      5
#define TILING_KEY_BF16_MIX_FP16  17
#define TILING_KEY_BF16_MIX_FP32  25
#define TILING_KEY_FP16_MIX_BF16  11
#define TILING_KEY_FP16_MIX_FP32  27
#define TILING_KEY_FP32_MIX_BF16  13
#define TILING_KEY_FP32_MIX_FP16  21

// Manual tiling data copy from GM to local struct.
// Replaces the CANN GET_TILING_DATA macro for megakernel compatibility.
inline __aicore__ void InitTilingData(const __gm__ MoeTokenUnpermuteTilingData* p_tilingdata,
                                      MoeTokenUnpermuteTilingData& tilingdata)
{
    tilingdata.hidden_size = p_tilingdata->hidden_size;
    tilingdata.top_k = p_tilingdata->top_k;
    tilingdata.num_out_tokens = p_tilingdata->num_out_tokens;
    tilingdata.hidden_splited_length = p_tilingdata->hidden_splited_length;
    tilingdata.hidden_splited_num = p_tilingdata->hidden_splited_num;
    tilingdata.hidden_splited_remain = p_tilingdata->hidden_splited_remain;
    tilingdata.tokens_core_length = p_tilingdata->tokens_core_length;
    tilingdata.tokens_core_remain = p_tilingdata->tokens_core_remain;
    tilingdata.tokens_splited_length = p_tilingdata->tokens_splited_length;
    tilingdata.tokens_splited_num = p_tilingdata->tokens_splited_num;
    tilingdata.tokens_splited_remain = p_tilingdata->tokens_splited_remain;
    tilingdata.buffer_num = p_tilingdata->buffer_num;
    tilingdata.usedCoreNum = p_tilingdata->usedCoreNum;
    tilingdata.tilingKey = p_tilingdata->tilingKey;
    tilingdata.workSpaceSize = p_tilingdata->workSpaceSize;
    // AscendC::printf("tilingdata.hidden_size:%d\n", tilingdata.hidden_size);
    // AscendC::printf("tilingdata.top_k:%d\n", tilingdata.top_k);
    // AscendC::printf("tilingdata.num_out_tokens:%d\n", tilingdata.num_out_tokens);
    // AscendC::printf("tilingdata.hidden_splited_length:%d\n", tilingdata.hidden_splited_length);
    // AscendC::printf("tilingdata.hidden_splited_num:%d\n", tilingdata.hidden_splited_num);
    // AscendC::printf("tilingdata.hidden_splited_remain:%d\n", tilingdata.hidden_splited_remain);
    // AscendC::printf("tilingdata.tokens_core_length:%d\n", tilingdata.tokens_core_length);
    // AscendC::printf("tilingdata.tokens_core_remain:%d\n", tilingdata.tokens_core_remain);
    // AscendC::printf("tilingdata.tokens_splited_length:%d\n", tilingdata.tokens_splited_length);
    // AscendC::printf("tilingdata.tokens_splited_num:%d\n", tilingdata.tokens_splited_num);
    // AscendC::printf("tilingdata.tokens_splited_remain:%d\n", tilingdata.tokens_splited_remain);
    // AscendC::printf("tilingdata.buffer_num:%d\n", tilingdata.buffer_num);
    // AscendC::printf("tilingdata.usedCoreNum:%d\n", tilingdata.usedCoreNum);
    // AscendC::printf("tilingdata.tilingKey:%d\n", tilingdata.tilingKey);
    // AscendC::printf("tilingdata.workSpaceSize:%d\n", tilingdata.workSpaceSize);
}

inline __aicore__ bool TilingKeyIs(const MoeTokenUnpermuteTilingData& tilingData, int64_t tilingKey)
{
    return tilingKey == tilingData.tilingKey;
}

#define MOE_TOKEN_UNPERMUTE_IMPL(T1, T2, T3, haveProbs)                                     \
    do {                                                                                    \
        KernelMoeTokenUnpermute<T1, T2, T3, haveProbs> op;                                  \
        op.Init(permuted_tokens, sorted_indices, probs, unpermuted_tokens,                  \
                &tilingData, &pipe, i);                                                     \
        op.Process();                                                                       \
    } while (0)

// Modified to work with MegaKernel framework: use ios for input/output addresses, args for tiling data.
// Parameter i is the tile index (replaces GetBlockIdx in the original CANN kernel).
extern "C" __attribute__((noinline)) __aicore__ void moe_token_unpermute_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t i = sysArgs->blockIdx;
    const uint16_t j = sysArgs->blockDim;

    // Get input/output addresses from ios
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    GM_ADDR permuted_tokens = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR sorted_indices = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR probs = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR unpermuted_tokens = (GM_ADDR)(ios_ptr[3]);

    if (args == nullptr) {
        return;
    }
    TPipe pipe;

    // Get tiling data from args via manual field copy
    MoeTokenUnpermuteTilingData tilingData;
    InitTilingData((const __gm__ MoeTokenUnpermuteTilingData*)args, tilingData);

#if __CCE_AICORE__ == 200
    if (TilingKeyIs(tilingData, TILING_KEY_FP16_NOPROB)) {
        //AscendC::printf("BR TILING_KEY_FP16_NOPROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, half, false);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP16_PROB)) {
        //AscendC::printf("BR TILING_KEY_FP16_PROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, half, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP16_MIX_FP32)) {
        //AscendC::printf("BR TILING_KEY_FP16_MIX_FP32\n");
        // mix mode: tokens=FP16, probs=FP32
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, float, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_NOPROB)) {
        //AscendC::printf("BR TILING_KEY_FP32_NOPROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, float, false);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_PROB)) {
        //AscendC::printf("BR TILING_KEY_FP32_PROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, float, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_MIX_FP16)) {
        //AscendC::printf("BR TILING_KEY_FP32_MIX_FP16\n");
        // mix mode: tokens=FP32, probs=FP16
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, half, true);
    }
#else
    //==================================BF16==================================
    if (TilingKeyIs(tilingData, TILING_KEY_BF16_NOPROB)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        //AscendC::printf("BR TILING_KEY_BF16_NOPROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(bfloat16_t, int32_t, bfloat16_t, false);
    } else if (TilingKeyIs(tilingData, TILING_KEY_BF16_PROB)) {
        //AscendC::printf("BR TILING_KEY_BF16_PROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(bfloat16_t, int32_t, bfloat16_t, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_BF16_MIX_FP16)) {
        //AscendC::printf("BR TILING_KEY_BF16_MIX_FP16\n");
        // mix mode: tokens=BF16, probs=FP16
        MOE_TOKEN_UNPERMUTE_IMPL(bfloat16_t, int32_t, half, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_BF16_MIX_FP32)) {
        //AscendC::printf("BR TILING_KEY_BF16_MIX_FP32\n");
        // mix mode: tokens=BF16, probs=FP32
        MOE_TOKEN_UNPERMUTE_IMPL(bfloat16_t, int32_t, float, true);
#endif
    }
    //==================================FP16==================================
    else if (TilingKeyIs(tilingData, TILING_KEY_FP16_NOPROB)) {
        //AscendC::printf("BR TILING_KEY_FP16_NOPROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, half, false);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP16_PROB)) {
        //AscendC::printf("BR TILING_KEY_FP16_PROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, half, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP16_MIX_BF16)) {
        //AscendC::printf("BR TILING_KEY_FP16_MIX_BF16\n");
        // mix mode: tokens=FP16, probs=BF16
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, bfloat16_t, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP16_MIX_FP32)) {
        //AscendC::printf("BR TILING_KEY_FP16_MIX_FP32\n");
        // mix mode: tokens=FP16, probs=FP32
        MOE_TOKEN_UNPERMUTE_IMPL(half, int32_t, float, true);
    }
    //==================================FP32==================================
    else if (TilingKeyIs(tilingData, TILING_KEY_FP32_NOPROB)) {
        //AscendC::printf("BR TILING_KEY_FP32_NOPROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, float, false);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_PROB)) {
        //AscendC::printf("BR TILING_KEY_FP32_PROB\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, float, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_MIX_BF16)) {
        // mix mode: tokens=FP32, probs=BF16
        //AscendC::printf("BR TILING_KEY_FP32_MIX_BF16\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, bfloat16_t, true);
    } else if (TilingKeyIs(tilingData, TILING_KEY_FP32_MIX_FP16)) {
        // mix mode: tokens=FP32, probs=FP16
        //AscendC::printf("BR TILING_KEY_FP32_MIX_FP16\n");
        MOE_TOKEN_UNPERMUTE_IMPL(float, int32_t, half, true);
    } 
#endif
    else {
        //AscendC::printf("TILLING KEY NOT SUPPORT YET\n");
    }
}

extern "C" __global__ __aicore__ void moe_token_unpermute()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_token_unpermute_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
