/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * PackScatterDsaC8Kv Kernel entry.
 */

#include "pk_kernel_args.h"
#include "pack_scatter_dsa_c8_kv.h"

using namespace AscendC;
using namespace mk::operators;

extern "C" __attribute__((noinline)) __aicore__ void pack_scatter_dsa_c8_kv_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    if (args == nullptr) {
        return;
    }
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // ios layout (inputs: latent, rope, scale, slot_mapping; output: kv_cache):
    __gm__ uint64_t *ios = (__gm__ uint64_t *)packedArgs;
    GM_ADDR latent = (GM_ADDR)(ios[0]);
    GM_ADDR rope = (GM_ADDR)(ios[1]);
    GM_ADDR scale = (GM_ADDR)(ios[2]);
    GM_ADDR slotMapping = (GM_ADDR)(ios[3]);
    GM_ADDR kvCache = (GM_ADDR)(ios[4]);

    const __gm__ PackScatterDsaC8KvTilingData *tiling =
        (const __gm__ PackScatterDsaC8KvTilingData *)args;

    KernelPackScatterDsaC8Kv op;
    op.Init(latent, rope, scale, slotMapping, kvCache, tiling, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void pack_scatter_dsa_c8_kv()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    pack_scatter_dsa_c8_kv_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
