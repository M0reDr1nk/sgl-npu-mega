/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * BladeRT is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// MC2 layout and allocation are supplied by the installed SDK.
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include "hccl/hccl_tiling.h"
#include "hccl/hccl_common.h"
#include "hccl/internal/hccl_tiling_msg.h"
extern "C" int mk_sdk_alloc_tiling_resource(void *, void *, void *, void **);
extern "C" std::size_t mk_sdk_hccl_tiling_bytes() {
    return sizeof(Mc2InitTiling) + sizeof(Mc2CcTiling);
}
extern "C" int mk_sdk_hccl_prepare_tiling(void *comm, void *stream, bool bf16,
    void *tiling, std::size_t bytes, void **context, int *stage) {
    *stage = 0;
    if (!comm || !stream || !tiling || !context || bytes != mk_sdk_hccl_tiling_bytes()) return -1;
    char group[128]{};
    int result = HcclGetCommName(comm, group);
    if (result) return result;
    *stage = 1;
    struct Tiling { Mc2InitTiling init; Mc2CcTiling op; } data{};
    static_assert(offsetof(Tiling, op) == sizeof(Mc2InitTiling));
    const auto dtype = bf16 ? HCCL_DATA_TYPE_BFP16 : HCCL_DATA_TYPE_FP32;
    AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_ALLGATHER, "", HCCL_REDUCE_SUM,
        dtype, dtype, AscendC::HCCL_SERVER_TYPE_CCU);
    // SDK Mc2CcTilingConfig expansion table: CCU_SCHED is 6.
    // HcclOpExpansionMode's query enum uses a different value.
    config.SetCommEngine(6);
    config.SetCommBlockNum(1);
    result = config.GetTiling(data.init);
    if (!result) result = config.GetTiling(data.op);
    if (result) return result;
    std::memcpy(tiling, &data, sizeof(data));
    *stage = 2;
    result = mk_sdk_alloc_tiling_resource(comm, stream, tiling, context);
    if (!result) *stage = 4;
    return result;
}
extern "C" int mk_sdk_hccl_query_mode(void *comm, int *value) {
    HcclConfigTypeOpExpansionMode mode{};
    int result = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, sizeof(mode), &mode);
    if (!result) *value = static_cast<int>(mode);
    return result;
}

extern "C" HcclResult HcclSelectAlgGraphMode(const char *, uint64_t, HcclDataType, HcclReduceOp,
    HcclCMDType, uint32_t, bool *, char *) __attribute__((weak));
extern "C" HcclResult HcclGetAlgExecParamGraphMode(const char *, const char *, uint64_t, void *, void *,
    HcclCMDType, bool, HcclDataType, HcclReduceOp, void **, uint64_t *, uint32_t) __attribute__((weak));

extern "C" int mk_sdk_prepare_allreduce(void *comm, uint64_t count, bool bf16, uint32_t vectorCores,
    char *algorithm, void **context, uint64_t *bytes)
{
    if (HcclSelectAlgGraphMode == nullptr || HcclGetAlgExecParamGraphMode == nullptr) {
        return HCCL_E_NOT_SUPPORT;
    }
    char group[128]{};
    int result = HcclGetCommName(comm, group);
    if (result != HCCL_SUCCESS) {
        return result;
    }
    const auto dtype = bf16 ? HCCL_DATA_TYPE_BFP16 : HCCL_DATA_TYPE_FP32;
    bool aiv = false;
    result = HcclSelectAlgGraphMode(group, count, dtype, HCCL_REDUCE_SUM, HCCL_CMD_ALLREDUCE,
        vectorCores, &aiv, algorithm);
    if (result != HCCL_SUCCESS || !aiv) {
        return result == HCCL_SUCCESS ? HCCL_E_NOT_SUPPORT : result;
    }
    char tag[64]{};
    std::snprintf(tag, sizeof(tag), "mk_ar_%d_%" PRIu64, static_cast<int>(dtype), count);
    // Tensor addresses are passed to the SDK child through MK's bound slots.
    // 张量地址由 MK 绑定，通信描述符只保存 SDK 的通信资源和分块信息。
    return HcclGetAlgExecParamGraphMode(tag, group, count, nullptr, nullptr, HCCL_CMD_ALLREDUCE,
        false, dtype, HCCL_REDUCE_SUM, context, bytes, vectorCores);
}
