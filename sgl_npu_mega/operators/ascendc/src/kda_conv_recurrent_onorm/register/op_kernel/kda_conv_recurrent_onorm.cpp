#include "pk_kernel.h"
#include "kernel_operator.h"
#include "kda_chain.h"

extern "C" __attribute__((noinline)) __aicore__ void kda_conv_recurrent_onorm_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    if (args == nullptr || tCnt == 0) {
        return;
    }
    const auto *tiling = (const __gm__ mk::operators::KdaChainTiling *)args;
    if (tiling->betaFp32) {
        mk::operators::kda::Run<float>(ios, tiling, tId, tCnt);
    } else {
        mk::operators::kda::Run<bfloat16_t>(ios, tiling, tId, tCnt);
    }
}

extern "C" __global__ __aicore__ void kda_conv_recurrent_onorm()
{
    kda_conv_recurrent_onorm_impl_v2(nullptr, nullptr, 0, 0);
}
