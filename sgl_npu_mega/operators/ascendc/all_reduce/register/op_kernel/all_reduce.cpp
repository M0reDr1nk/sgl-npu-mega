#include "pk_kernel_args.h"

#ifdef ENABLE_PLATFORM_A3
#include "kernel_operator.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#endif
#include "shmem.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include "../op_host/allreduce_tiling.h"
#include "allreduce.h"

extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[1]);
    // workspace shmem_buf (ios[2]): 框架在 shmem 上自动分配，用作通信基址
    GM_ADDR shmemBuf = (GM_ADDR)(ios_ptr[2]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }
    pk_runtime::OperatorWait(sysArgs);
    all_reduce_shmem<bfloat16_t>(inData, outData, shmemBuf, len, rank, rankSize, tileI);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    allreduce_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

#else

#include "kernel_operator.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#endif
#include "shmem.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include "../op_host/allreduce_tiling.h"
#include "allreduce.h"

// ios: [x, y, stage, sync]
extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[1]);
    // oneshot workspaces (框架在 shmem 上自动分配):
    //   ios[2] stage_shmem  本 rank 数据暂存区
    //   ios[3] sync_shmem   ready flag 同步区
    GM_ADDR stageShmem = (GM_ADDR)(ios_ptr[2]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[3]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rowSize = tiling_ptr->rowSize;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    (void)tileCnt;

    const uint32_t columns = tiling_ptr->onehotColumns;
    if (tileI >= rankSize * columns) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }

    pk_runtime::OperatorWait(sysArgs);
    allreduce_one<bfloat16_t>(
        inData, outData, stageShmem, syncShmem,
        len, rowSize, rank, rankSize, tileI, tiling_ptr->useDoubleBank != 0, columns);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    allreduce_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

// ios: [x, stage, sync]
extern "C" __attribute__((noinline)) __aicore__ void allreduce_publish_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR stageShmem = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[2]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rowSize = tiling_ptr->rowSize;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    (void)tileCnt;

    pk_runtime::OperatorWait(sysArgs);
    if (tileI >= rankSize) {
        return;
    }
    allreduce_publish_stage<bfloat16_t>(
        inData, stageShmem, syncShmem,
        len, rowSize, rank, rankSize, tileI);
}

// ios: [stage, sync, y]
extern "C" __attribute__((noinline)) __aicore__ void allreduce_consume_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    const uint16_t tileCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR stageShmem = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR syncShmem = (GM_ADDR)(ios_ptr[1]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[2]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rowSize = tiling_ptr->rowSize;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    (void)tileCnt;

    if (tileI >= rankSize) {
        pk_runtime::OperatorWait(sysArgs);
        return;
    }

    pk_runtime::OperatorWait(sysArgs);
    allreduce_consume_stage<bfloat16_t>(
        outData, stageShmem, syncShmem,
        len, rowSize, rank, rankSize, tileI);
}

extern "C" __global__ __aicore__ void allreduce_publish_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    allreduce_publish_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

extern "C" __global__ __aicore__ void allreduce_consume_kernel(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    allreduce_consume_kernel_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}

#ifdef ENABLE_PLATFORM_A5
#include "allreduce_rsag.h"
#endif

#endif
