#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "kv_quant_sparse_flash_attention.h"

using namespace AscendC;

namespace {

constexpr uint32_t IOS_QUERY = 0;
constexpr uint32_t IOS_KEY = 1;
constexpr uint32_t IOS_VALUE = 2;
constexpr uint32_t IOS_SPARSE_INDICES = 3;

constexpr uint32_t IOS_BLOCK_TABLE = 4;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS_QUERY = 5;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS_KV = 6;
constexpr uint32_t IOS_ATTENTION_OUT = 7;
constexpr uint32_t IOS_WORKSPACE = 8;

__aicore__ inline Mega::KvQuantSparseFlashAttentionMkParams ParseIos(__gm__ uint8_t *ios)
{
    __gm__ uint64_t *iosPtr = (__gm__ uint64_t *)ios;
    // Shape-carrier input: only its host-visible extent participates in output
    // shape inference; the device kernel does not read its contents.
   
    Mega::KvQuantSparseFlashAttentionMkParams params;
    params.query = (GM_ADDR)iosPtr[IOS_QUERY];
    params.key = (GM_ADDR)iosPtr[IOS_KEY];
    params.value = (GM_ADDR)iosPtr[IOS_VALUE];
    params.sparseIndices = (GM_ADDR)iosPtr[IOS_SPARSE_INDICES];
    params.blockTable = (GM_ADDR)iosPtr[IOS_BLOCK_TABLE];
    params.actualSeqLengthsQ = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS_QUERY];
    params.actualSeqLengthsKv = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS_KV];
    params.workspace = (GM_ADDR)iosPtr[IOS_WORKSPACE];
    params.attentionOut = (GM_ADDR)iosPtr[IOS_ATTENTION_OUT];
    return params;
}

template <typename Q_T, typename KV_T, typename OUTPUT_T>
__aicore__ inline void RunTyped(
    const Mega::KvQuantSparseFlashAttentionTileParams &tile,
    __gm__ Mega::KvQuantSparseFlashAttentionTilingDataMla *tiling)
{
    Mega::DispatchKvLayout<Q_T, KV_T, OUTPUT_T>(tile, tiling);
}

} // namespace

extern "C" __attribute__((noinline)) __aicore__ void kv_quant_sparse_flash_attention_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    Mega::KvQuantSparseFlashAttentionMkParams params = ParseIos(ios);
    __gm__ Mega::KvQuantSparseFlashAttentionTilingDataMla *tiling =
        (__gm__ Mega::KvQuantSparseFlashAttentionTilingDataMla *)args;

    Mega::KvQuantSparseFlashAttentionTileParams tile;
    if (!Mega::BuildDecodeTileParams(params, tiling,
        static_cast<uint32_t>(tId), static_cast<uint32_t>(tCnt), tile)) {
        return;
    }

    if (tiling->queryDtype == Mega::QSFA_DTYPE_BFLOAT16) {
        if (tiling->keyDtype == Mega::QSFA_DTYPE_FLOAT8_E4M3FN) {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<bfloat16_t, fp8_e4m3fn_t, bfloat16_t>(tile, tiling);
        } else if (tiling->keyDtype == Mega::QSFA_DTYPE_HIFLOAT8) {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<bfloat16_t, hifloat8_t, bfloat16_t>(tile, tiling);
        } else {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<bfloat16_t, int8_t, bfloat16_t>(tile, tiling);
        }
    } else {
        if (tiling->keyDtype == Mega::QSFA_DTYPE_FLOAT8_E4M3FN) {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<half, fp8_e4m3fn_t, half>(tile, tiling);
        } else if (tiling->keyDtype == Mega::QSFA_DTYPE_HIFLOAT8) {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<half, hifloat8_t, half>(tile, tiling);
        } else {
            pk_runtime::OperatorWait(sysArgs);
            RunTyped<half, int8_t, half>(tile, tiling);
        }
    }
}

extern "C" __global__ __aicore__ void kv_quant_sparse_flash_attention()
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        kv_quant_sparse_flash_attention_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
    }
}
