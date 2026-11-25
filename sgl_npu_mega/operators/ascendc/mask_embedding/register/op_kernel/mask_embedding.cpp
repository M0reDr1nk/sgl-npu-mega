/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// MaskEmbedding Kernel 入口 (megakernel A5 接入)
// 从 D:\code\megakernel\examples\mask_embedding\kernel\mask_embedding.cpp 移植。
// 仅改写入口(mask_embedding_forward_impl → mask_embedding_impl)以匹配框架的
// ios/tileId 注入约定, KernelSpeculativeOffset::Init/Process/CopyIn/Compute/CopyOut
// 逻辑保持原样(见 mask_embedding.h)。

#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/mask_embedding_tiling.h"
#include "mask_embedding.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void mask_embedding_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    (void)tCnt;
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR input_x   = (GM_ADDR)(ios_ptr[0]);   // input  x(INT64, [M, numCol])
    GM_ADDR output_y  = (GM_ADDR)(ios_ptr[1]);   // output y(INT64, [M, numCol])
    GM_ADDR vocab_mask = (GM_ADDR)(ios_ptr[2]);  // output mask(U8, [M, numCol])

    const __gm__ MaskEmbeddingTilingData* tiling = (const __gm__ MaskEmbeddingTilingData*)args;

    uint64_t current_work_idx = tId;  // 每个 tile 处理一行: tId = 行号 (与原 current_work_idx 语义一致)

    KernelSpeculativeOffset<int64_t> op;

    op.Init(
        input_x,                              // GM_ADDR x（输入X的GM地址）
        output_y,                             // GM_ADDR y（输出Y的GM地址）
        vocab_mask,                           // GM_ADDR vocab_mask（词表掩码GM地址）
        static_cast<int32_t>(tiling->numCol), // 列数 numCol
        tiling->org_vocab_start_index,        // 原始词表起始索引
        tiling->org_vocab_end_index,          // 原始词表结束索引
        tiling->added_vocab_start_index,      // 新增词表起始索引
        tiling->added_vocab_end_index,        // 新增词表结束索引
        tiling->added_offset_val,
        tiling->org_vocab_start_index_float,
        static_cast<int64_t>(current_work_idx) // 当前行号
    );
    op.Process();
    return;
}

extern "C" __global__ __aicore__ void mask_embedding()
{
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        mask_embedding_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
    }
    return;
}
