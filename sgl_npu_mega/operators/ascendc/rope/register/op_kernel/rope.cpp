/**
 * Rope kernel implementation for MegaKernel.
 * Uses pipe_barrier(PIPE_V) instead of pipe_barrier(PIPE_ALL)
 * to avoid cross-core synchronization deadlocks.
 */
#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "acl/acl.h"
#include "../op_host/rope_tiling_data.h"
#include "rope_megakernel.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void rope_with_sin_cos_cache_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    __gm__ uint8_t* position = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t* query = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t* key = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t* cosSinCache = (__gm__ uint8_t*)(args_ptr[3]);
    __gm__ uint8_t* queryOut = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t* keyOut = (__gm__ uint8_t*)(args_ptr[5]);
    RopeWithSinCosCacheTilingData tilingData;
    __gm__ RopeWithSinCosCacheTilingData* ptr2 = (__gm__ RopeWithSinCosCacheTilingData*)args;
    tilingData.core_num_use = ptr2->core_num_use;
    tilingData.num_tokens = ptr2->num_tokens;
    tilingData.num_q_heads = ptr2->num_q_heads;
    tilingData.num_kv_heads = ptr2->num_kv_heads;
    tilingData.head_size = ptr2->head_size;
    tilingData.rotary_dim = ptr2->rotary_dim;
    tilingData.mrope_section0 = ptr2->mrope_section0;
    tilingData.mrope_section1 = ptr2->mrope_section1;
    tilingData.mrope_section2 = ptr2->mrope_section2;
    tilingData.q_leading_dimension = ptr2->q_leading_dimension;
    tilingData.k_leading_dimension = ptr2->k_leading_dimension;
    tilingData.isNeoxStyle = ptr2->isNeoxStyle;
    tilingData.front_core = ptr2->front_core;
    tilingData.tail_core = ptr2->tail_core;
    tilingData.num_tokens_front_core_each_loop = ptr2->num_tokens_front_core_each_loop;
    tilingData.num_tokens_tail_core_each_loop = ptr2->num_tokens_tail_core_each_loop;
    tilingData.num_tokens_each_front_core = ptr2->num_tokens_each_front_core;
    tilingData.num_tokens_each_tail_core = ptr2->num_tokens_each_tail_core;
    tilingData.loop_time_each_front_core = ptr2->loop_time_each_front_core;
    tilingData.loop_time_each_tail_core = ptr2->loop_time_each_tail_core;
    tilingData.num_tokens_front_core_last_loop = ptr2->num_tokens_front_core_last_loop;
    tilingData.num_tokens_tail_core_last_loop = ptr2->num_tokens_tail_core_last_loop;
    tilingData.dataType = ptr2->dataType;

    if (tilingData.dataType == ROPE_TENSOR_DTYPE_BF16) {
        KernelRopeNeoX<bfloat16_t> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData.dataType == TENSOR_DTYPE_FLOAT16) {
        KernelRopeNeoX<half> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData.dataType == ROPE_TENSOR_DTYPE_FLOAT) {
        KernelRopeNeoX<float> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, tId, tCnt);
        op.Process();
    }

    return;
}

extern "C" __global__ __aicore__ void rope_with_sin_cos_cache()
{
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        rope_with_sin_cos_cache_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
    }
    return;
}
