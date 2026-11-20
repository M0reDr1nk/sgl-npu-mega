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

extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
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
        return;
    }
    all_reduce_shmem<bfloat16_t>(inData, outData, shmemBuf, len, rank, rankSize, tileI);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    allreduce_kernel_impl(nullptr, nullptr, 0, 0);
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

extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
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

    if (tileI >= rankSize) {
        return;
    }

    allreduce_one<bfloat16_t>(
        inData, outData, stageShmem, syncShmem,
        len, rowSize, rank, rankSize, tileI);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    allreduce_kernel_impl(nullptr, nullptr, 0, 0);
}

#endif