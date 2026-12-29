/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * PackScatterDsaIndexK Kernel entry.
 */

#include "pk_kernel.h"
#include "pack_scatter_dsa_index_k.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void pack_scatter_dsa_index_k_impl_v2(
    __gm__ const uint64_t *packedArgs, __gm__ const uint8_t *args,
    uint16_t tId, uint16_t tCnt)
{
    if (args == nullptr) {
        return;
    }

    // ios layout (inputs: k, scale, slot_mapping, k_cache_in, scale_cache_in;
    // outputs: k_cache_out, scale_cache_out):
    __gm__ uint64_t *ios = (__gm__ uint64_t *)packedArgs;
    GM_ADDR k = (GM_ADDR)(ios[0]);
    GM_ADDR scale = (GM_ADDR)(ios[1]);
    GM_ADDR slotMapping = (GM_ADDR)(ios[2]);
    GM_ADDR kCache = (GM_ADDR)(ios[5]);
    GM_ADDR scaleCache = (GM_ADDR)(ios[6]);

    const __gm__ PackScatterDsaIndexKTilingData *tiling =
        (const __gm__ PackScatterDsaIndexKTilingData *)args;

    KernelPackScatterDsaIndexK op;
    op.Init(k, scale, slotMapping, kCache, scaleCache, tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void pack_scatter_dsa_index_k()
{
    pack_scatter_dsa_index_k_impl_v2((__gm__ const uint64_t *)nullptr, nullptr, 0, 0);
}
