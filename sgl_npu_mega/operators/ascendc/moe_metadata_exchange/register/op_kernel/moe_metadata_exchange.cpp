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

#include "../op_host/moe_metadata_exchange_tiling.h"
#include "moe_metadata_exchange.h"

extern "C" __attribute__((noinline)) __aicore__ void moe_metadata_exchange_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios[]: input local cumsum, output global cumsum matrix, then workspaces.
    if (ios == nullptr || args == nullptr || tileNum != 1) {
        return;
    }

    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    __gm__ int64_t *localCumsum = reinterpret_cast<__gm__ int64_t *>(io[0]);
    __gm__ int64_t *cumsumMatrix = reinterpret_cast<__gm__ int64_t *>(io[1]);
    __gm__ uint8_t *commShmem = reinterpret_cast<__gm__ uint8_t *>(io[2]);
    __gm__ int64_t *stageCumsum = reinterpret_cast<__gm__ int64_t *>(
        commShmem + mk::operators::moe_ep::kSyncBytes);
    __gm__ int32_t *syncShmem = reinterpret_cast<__gm__ int32_t *>(commShmem);
    const __gm__ mk::operators::MoeMetadataExchangeTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::MoeMetadataExchangeTilingData *>(args);

    MoeMetadataExchange::Run(
        localCumsum, cumsumMatrix, stageCumsum, syncShmem, tiling, tileIdx);
}

extern "C" __global__ __aicore__ void moe_metadata_exchange()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_metadata_exchange_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
