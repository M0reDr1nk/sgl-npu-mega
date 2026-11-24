#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "quant_lightning_indexer.h"

using namespace AscendC;
using namespace QLICommon;
using namespace QLIKernel;

namespace {

constexpr uint32_t IOS_QUERY = 0;
constexpr uint32_t IOS_KEY = 1;
constexpr uint32_t IOS_WEIGHTS = 2;
constexpr uint32_t IOS_QUERY_DEQUANT_SCALE = 3;
constexpr uint32_t IOS_KEY_DEQUANT_SCALE = 4;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS_QUERY = 5;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS_KEY = 6;
constexpr uint32_t IOS_BLOCK_TABLE = 7;
constexpr uint32_t IOS_WORKSPACE = 9;
constexpr uint32_t IOS_SPARSE_INDICES = 8;

__aicore__ inline Mega::QuantLightningIndexerMkParams ParseIos(__gm__ uint8_t *ios)
{
    __gm__ uint64_t *iosPtr = (__gm__ uint64_t *)((__gm__ char *)ios);

    Mega::QuantLightningIndexerMkParams params;
    params.query = (GM_ADDR)iosPtr[IOS_QUERY];
    params.key = (GM_ADDR)iosPtr[IOS_KEY];
    params.weights = (GM_ADDR)iosPtr[IOS_WEIGHTS];
    params.queryScale = (GM_ADDR)iosPtr[IOS_QUERY_DEQUANT_SCALE];
    params.keyScale = (GM_ADDR)iosPtr[IOS_KEY_DEQUANT_SCALE];
    params.actualSeqLengthsQ = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS_QUERY];
    params.actualSeqLengthsK = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS_KEY];
    params.blockTable = (GM_ADDR)iosPtr[IOS_BLOCK_TABLE];
    params.workspace = (GM_ADDR)iosPtr[IOS_WORKSPACE];
    params.sparseIndices = (GM_ADDR)iosPtr[IOS_SPARSE_INDICES];
    return params;
}

template <typename QliType>
__aicore__ inline void RunQuantLightningIndexer(
    const Mega::QuantLightningIndexerMkParams &params,
    __gm__ QLITilingData *tiling,
    uint32_t tileId,
    uint32_t tileNum)
{
    Mega::QuantLightningIndexerMkKernel<QliType> op;
    op.Process(params, tiling, tileId, tileNum);
}

template <typename Q_T, typename K_T, typename W_T, typename SCALE_T,
          typename QK_T, typename SCORE_T>
__aicore__ inline void RunTypedByKeyLayout(
    const Mega::QuantLightningIndexerMkParams &params,
    __gm__ QLITilingData *tiling,
    uint32_t tileId,
    uint32_t tileNum)
{
    if (tiling->keyLayout == Mega::QLI_LAYOUT_PA_BSND) {
        using QliType = QLIType<Q_T, K_T, int32_t,
                                true, LI_LAYOUT::BSND, LI_LAYOUT::PA_BSND,
                                W_T, SCALE_T, QK_T, SCORE_T>;
        RunQuantLightningIndexer<QliType>(params, tiling, tileId, tileNum);
    } else {
        using QliType = QLIType<Q_T, K_T, int32_t,
                                false, LI_LAYOUT::BSND, LI_LAYOUT::BSND,
                                W_T, SCALE_T, QK_T, SCORE_T>;
        RunQuantLightningIndexer<QliType>(params, tiling, tileId, tileNum);
    }
}

} // namespace

extern "C" __attribute__((noinline)) __aicore__ void quant_lightning_indexer_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    Mega::QuantLightningIndexerMkParams params = ParseIos(ios);
    __gm__ QLITilingData *tiling = (__gm__ QLITilingData *)args;
    uint32_t tileId = static_cast<uint32_t>(tId);
    uint32_t tileNum = static_cast<uint32_t>(tCnt);

    if (tiling->queryDtype == Mega::QLI_DTYPE_FLOAT8_E4M3FN) {
        if (tiling->weightsDtype == Mega::QLI_DTYPE_FLOAT16) {
            pk_runtime::OperatorWait(sysArgs);
            RunTypedByKeyLayout<fp8_e4m3fn_t, fp8_e4m3fn_t,
                                half, half, float32_t, uint16_t>(
                params, tiling, tileId, tileNum);
        } else {
            pk_runtime::OperatorWait(sysArgs);
            RunTypedByKeyLayout<fp8_e4m3fn_t, fp8_e4m3fn_t,
                                bfloat16_t, float32_t, float32_t, uint16_t>(
                params, tiling, tileId, tileNum);
        }
    } else if (tiling->queryDtype == Mega::QLI_DTYPE_HIFLOAT8) {
        pk_runtime::OperatorWait(sysArgs);
        RunTypedByKeyLayout<hifloat8, hifloat8,
                            bfloat16_t, float32_t, float32_t, uint16_t>(
            params, tiling, tileId, tileNum);
    } else {
        pk_runtime::OperatorWait(sysArgs);
        RunTypedByKeyLayout<int8_t, int8_t,
                            half, half, int32_t, uint32_t>(
            params, tiling, tileId, tileNum);
    }
}

extern "C" __global__ __aicore__ void quant_lightning_indexer()
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        quant_lightning_indexer_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
    }
}
