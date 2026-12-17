#include "pk_kernel.h"
#include "kernel_operator.h"
#include "kda_chain.h"

extern "C" __attribute__((noinline)) __aicore__ void kda_conv_recurrent_onorm_direct_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    if (args == nullptr || tId >= tCnt) {
        return;
    }
    const auto *tiling = (const __gm__ mk::operators::KdaChainDirectTiling *)args;
    if (tiling->chain.betaFp32) {
        mk::operators::kda::Run<float, true>(ios, &tiling->chain, tId, tCnt, tiling->temporalSlots);
    } else {
        mk::operators::kda::Run<bfloat16_t, true>(ios, &tiling->chain, tId, tCnt, tiling->temporalSlots);
    }
}

extern "C" __global__ __aicore__ void kda_conv_recurrent_onorm_direct()
{
    kda_conv_recurrent_onorm_direct_impl_v2(nullptr, nullptr, 0, 0);
}
