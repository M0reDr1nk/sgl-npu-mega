#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "acl/acl.h"
#include "../op_host/reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_nd_kernel.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void reshape_and_cache_nd_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    // ios: 输入输出tensor指针
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    __gm__ uint8_t *keyIn = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *valueIn = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *keyCacheIn = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t *valueCacheIn = (__gm__ uint8_t*)(args_ptr[3]);
    __gm__ uint8_t *slotMapping = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t *keyCacheOut = (__gm__ uint8_t*)(args_ptr[5]);
    __gm__ uint8_t *valueCacheOut = (__gm__ uint8_t*)(args_ptr[6]);

    // args: tiling参数
    ReshapeAndCacheTilingData tilingData;
    __gm__ ReshapeAndCacheTilingData *ptr2 = (__gm__ ReshapeAndCacheTilingData*)args;
    tilingData.numTokens = ptr2->numTokens;
    tilingData.numHeads = ptr2->numHeads;
    tilingData.headSizeK = ptr2->headSizeK;
    tilingData.headSizeV = ptr2->headSizeV;
    tilingData.typeByte = ptr2->typeByte;
    tilingData.tilingKey = ptr2->tilingKey;
    tilingData.offsetV = ptr2->offsetV;
    tilingData.offsetK = ptr2->offsetK;
    tilingData.strideV = ptr2->strideV;
    tilingData.strideK = ptr2->strideK;

    uint32_t coreIdx = tId;
    uint32_t coreNum = tCnt;
    
    TPipe pipe;
    if (tilingData.tilingKey == 100000000) {
        ReshapeAndCacheNd<int8_t> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVEqual(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    } else if (tilingData.tilingKey == 101000000) {
        ReshapeAndCacheNd<int8_t> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVUnequalIncrement(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    } else if (tilingData.tilingKey == 102000000) {
        ReshapeAndCacheNd<int8_t> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVUnequal(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    } else if (tilingData.tilingKey == 200000000) {
        ReshapeAndCacheNd<half> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVEqual(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    } else if (tilingData.tilingKey == 201000000) {
        ReshapeAndCacheNd<half> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVUnequalIncrement(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    } else if (tilingData.tilingKey == 202000000) {
        ReshapeAndCacheNd<half> op;
        op.Init(&pipe, &tilingData, coreIdx, coreNum);
        op.ProcessKVUnequal(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOut, valueCacheOut);
    }
    
    return;
}

extern "C" __global__ __aicore__ void reshape_and_cache_nd()
{
    {
        const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
        reshape_and_cache_nd_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
    }
    return;
}
