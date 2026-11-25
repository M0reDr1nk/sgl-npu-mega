#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/layer_norm_v4_a5_tiling.h"
#include "arch35/layer_norm_v4_two_pass_perf.h"

using namespace AscendC;

template <typename Tfm, typename Tweight>
__aicore__ inline void LaunchLayerNormV4A5(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    __gm__ LayerNormV4A5TilingData* src, uint16_t tId)
{
    LayerNormV4A5TilingData td;
    td.a = src->a;
    td.aBlockFactor = src->aBlockFactor;
    td.aUbFactor = src->aUbFactor;
    td.aUbFactorAlignB32 = src->aUbFactorAlignB32;
    td.r = src->r;
    td.rAlign = src->rAlign;
    td.formerBlockUbLoops = src->formerBlockUbLoops;
    td.tailBlockUbLoops = src->tailBlockUbLoops;
    td.powerOfTwoForR = src->powerOfTwoForR;
    td.epsilon = src->epsilon;
    td.nullptrGamma = src->nullptrGamma;
    td.nullptrBeta = src->nullptrBeta;

    uint16_t blockNum = static_cast<uint16_t>((td.a + td.aBlockFactor - 1) / td.aBlockFactor);
    if (tId >= blockNum) return;
    TPipe pipe;
    LayerNormV4::LayerNormV4RegbaseTwoPassPerf<Tfm, Tweight, float> op(&td, &pipe, tId, blockNum);
    op.Init(x, gamma, beta, y, mean, rstd);
    op.Process();
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_layer_norm_v4_a5_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    (void)tCnt;
    __gm__ uint64_t* io = (__gm__ uint64_t*)ios;
    GM_ADDR x = (GM_ADDR)(io[0]);
    GM_ADDR gamma = (GM_ADDR)(io[2]);
    GM_ADDR beta = (GM_ADDR)(io[3]);
    GM_ADDR y = (GM_ADDR)(io[4]);
    GM_ADDR mean = (GM_ADDR)(io[5]);
    GM_ADDR rstd = (GM_ADDR)(io[6]);
    __gm__ LayerNormV4A5TilingData* tiling = (__gm__ LayerNormV4A5TilingData*)args;

    uint32_t key = tiling->tilingKey;
    switch (key) {
        case 500: LaunchLayerNormV4A5<float, float>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        case 502: LaunchLayerNormV4A5<float, bfloat16_t>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        
        case 510: LaunchLayerNormV4A5<half, float>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        case 511: LaunchLayerNormV4A5<half, half>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        case 512: LaunchLayerNormV4A5<half, bfloat16_t>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        
        case 520: LaunchLayerNormV4A5<bfloat16_t, float>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        case 522: LaunchLayerNormV4A5<bfloat16_t, bfloat16_t>(x, gamma, beta, y, mean, rstd, tiling, tId); break;
        
        default: break;
    }
}

extern "C" __global__ __aicore__ void tiled_layer_norm_v4_a5()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_layer_norm_v4_a5_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}