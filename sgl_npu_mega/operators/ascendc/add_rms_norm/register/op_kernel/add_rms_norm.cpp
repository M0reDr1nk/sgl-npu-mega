/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm.cpp
 * \brief
 */
#include "pk_kernel_args.h"
#include "add_rms_norm.h"
#include "add_rms_norm_split_d.h"
#include "add_rms_norm_merge_n.h"
#include "add_rms_norm_multi_n.h"
#include "add_rms_norm_single_n.h"
#include "../op_host/add_rms_norm_tiling.h"

using namespace AscendC;

inline __aicore__ void InitTilingData(const __gm__ uint8_t* p_tilingdata, AddRmsNormForwardTilingData* tilingdata)
{
    tilingdata->numRow = (*(const __gm__ uint32_t*)(p_tilingdata + 0));
    tilingdata->numCol = (*(const __gm__ uint32_t*)(p_tilingdata + 4));
    tilingdata->blockFactor = (*(const __gm__ uint32_t*)(p_tilingdata + 8));
    tilingdata->rowFactor = (*(const __gm__ uint32_t*)(p_tilingdata + 12));
    tilingdata->ubFactor = (*(const __gm__ uint32_t*)(p_tilingdata + 16));
    tilingdata->epsilon = (*(const __gm__ float*)(p_tilingdata + 20));
    tilingdata->avgFactor = (*(const __gm__ float*)(p_tilingdata + 24));
    tilingdata->tilingkey = (*(const __gm__ uint32_t*)(p_tilingdata + 28));
}

#define GENERAL_OP_IMPL(templateClass, ...)              \
    do {                                                 \
        templateClass<__VA_ARGS__> op(&pipe);            \
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData); \
        op.Process();                                    \
    } while (0)

inline __aicore__ void add_rms_norm_compute(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR x, GM_ADDR rstd,
    __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt, const pk_runtime::NativeSystemArgs *sysArgs)
{
    AddRmsNormForwardTilingData tilingData;
    __gm__ AddRmsNormForwardTilingData* ptr2 = (__gm__ AddRmsNormForwardTilingData*)args;
    tilingData.numRow = ptr2->numRow;
    tilingData.numCol = ptr2->numCol;
    tilingData.blockFactor = ptr2->blockFactor;
    tilingData.rowFactor = ptr2->rowFactor;
    tilingData.ubFactor = ptr2->ubFactor;
    tilingData.epsilon = ptr2->epsilon;
    tilingData.avgFactor = ptr2->avgFactor;
    tilingData.tilingkey = ptr2->tilingkey;

    uint32_t dtypekey = tilingData.tilingkey;
    if (dtypekey == 10) {
        KernelAddRmsNorm<half> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 20) {
        KernelAddRmsNorm<float> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 30) {
        KernelAddRmsNorm<bfloat16_t> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 11) {
        KernelAddRmsNormSplitD<half> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 21) {
        KernelAddRmsNormSplitD<float> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 31) {
        KernelAddRmsNormSplitD<bfloat16_t> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 12) {
        TPipe pipe;
        KernelAddRmsNormMergeN<half> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, &pipe, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 22) {
        TPipe pipe;
        KernelAddRmsNormMergeN<float> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, &pipe, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 32) {
        TPipe pipe;
        KernelAddRmsNormMergeN<bfloat16_t> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, &pipe, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 13) {
        KernelAddRmsNormSingleN<half> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 23) {
        KernelAddRmsNormSingleN<float> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 33) {
        KernelAddRmsNormSingleN<bfloat16_t> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    } else if (dtypekey == 14) {
        TPipe pipe;
        KernelAddRmsNormMultiN<half> op;
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData, &pipe, tId, tCnt);
        pk_runtime::OperatorWait(sysArgs);
        op.Process();
    }
}

extern "C" __attribute__((noinline)) __aicore__ void add_rms_norm_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* pointers = reinterpret_cast<__gm__ uint64_t*>(ios);
    add_rms_norm_compute((GM_ADDR)pointers[0], (GM_ADDR)pointers[1], (GM_ADDR)pointers[2],
        (GM_ADDR)pointers[3], (GM_ADDR)pointers[4], (GM_ADDR)pointers[5], args, tId, tCnt, sysArgs);
}

// Address-based BF16 entry used by the direct all-reduce fusion.  It avoids
// materializing the reduced shard in an intermediate local-GM tensor: x1Base
// is chosen so the regular tile offset lands directly on the remote symmetric
// shard returned by all_reduce_shmem<..., false>().
inline __aicore__ void add_rms_norm_bf16_addr_impl(
    GM_ADDR x1Base, GM_ADDR x2, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR x, GM_ADDR rstd,
    __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt)
{
    AddRmsNormForwardTilingData tilingData;
    __gm__ AddRmsNormForwardTilingData* ptr =
        (__gm__ AddRmsNormForwardTilingData*)args;
    tilingData.numRow = ptr->numRow;
    tilingData.numCol = ptr->numCol;
    tilingData.blockFactor = ptr->blockFactor;
    tilingData.rowFactor = ptr->rowFactor;
    tilingData.ubFactor = ptr->ubFactor;
    tilingData.epsilon = ptr->epsilon;
    tilingData.avgFactor = ptr->avgFactor;
    tilingData.tilingkey = ptr->tilingkey;

    KernelAddRmsNorm<bfloat16_t> op;
    op.Init(x1Base, x2, gamma, y, rstd, x, &tilingData, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR x, GM_ADDR rstd, GM_ADDR tiling)
{
    add_rms_norm_compute(x1, x2, gamma, y, x, rstd, tiling, GetBlockIdx(), GetBlockNum(), nullptr);
}
