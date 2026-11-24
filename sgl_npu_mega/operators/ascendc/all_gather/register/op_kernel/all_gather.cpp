#include "pk_kernel_args.h"
#include "kernel_operator.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#endif
#include "shmem.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include "../op_host/allgather_tiling.h"
#include "allgather.h"

#ifdef ENABLE_PLATFORM_A3

extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    // ios: [x, allgather_ranks, y, shmem_buf] — output at index 2, workspace at index 3
    GM_ADDR outData = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR shmemBuf = (GM_ADDR)(ios_ptr[3]);

    __gm__ AllGatherTilingData *tiling_ptr = (__gm__ AllGatherTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    uint32_t numTokens = tiling_ptr->numTokens;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }
    pk_runtime::OperatorWait(sysArgs);
    all_gather_shmem(inData, outData, shmemBuf, len, rank, rankSize, tileI, numTokens);
}

extern "C" __global__ __aicore__ void all_gather_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    all_gather_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

#else  // !ENABLE_PLATFORM_A3

// ios: [x, allgather_ranks, y, shmem_buf, sync]
extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR shmemBuf = (GM_ADDR)(ios_ptr[3]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[4]);

    __gm__ AllGatherTilingData *tiling_ptr = (__gm__ AllGatherTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    uint32_t numTokens = tiling_ptr->numTokens;
    (void)tileCnt;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }
    pk_runtime::OperatorWait(sysArgs);
    all_gather_shmem(
        inData, outData, shmemBuf, syncShmem, len, rank, rankSize, tileI, numTokens);
}

extern "C" __global__ __aicore__ void all_gather_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    all_gather_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

// ios: [x, allgather_ranks, stage, sync]
extern "C" __attribute__((noinline)) __aicore__ void all_gather_publish_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR stageShmem = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[3]);

    __gm__ AllGatherTilingData *tiling_ptr = (__gm__ AllGatherTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    (void)tileCnt;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }
    pk_runtime::OperatorWait(sysArgs);
    all_gather_publish_stage(
        inData, stageShmem, syncShmem, len, rank, rankSize, tileI);
}

// ios: [stage, sync, allgather_ranks, y]
extern "C" __attribute__((noinline)) __aicore__ void all_gather_consume_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR stageShmem = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[3]);

    __gm__ AllGatherTilingData *tiling_ptr = (__gm__ AllGatherTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    uint32_t numTokens = tiling_ptr->numTokens;
    (void)tileCnt;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }
    pk_runtime::OperatorWait(sysArgs);
    all_gather_consume_stage(
        outData, stageShmem, syncShmem, len, rank, rankSize, tileI, numTokens);
}

extern "C" __global__ __aicore__ void all_gather_publish_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    all_gather_publish_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

extern "C" __global__ __aicore__ void all_gather_consume_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    all_gather_consume_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

#endif  // ENABLE_PLATFORM_A3
