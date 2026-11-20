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

extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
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
        return;
    }
    all_gather_shmem(inData, outData, shmemBuf, len, rank, rankSize, tileI, numTokens);
}

extern "C" __global__ __aicore__ void all_gather_kernel(){
    all_gather_kernel_impl(nullptr, nullptr, 0, 0);
}
