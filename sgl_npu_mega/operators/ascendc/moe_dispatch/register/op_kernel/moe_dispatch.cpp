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

#include "../op_host/moe_dispatch_tiling.h"
#include "moe_dispatch.h"

extern "C" __attribute__((noinline)) __aicore__ void moe_dispatch_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // ios[] follows schema order:
    //   inputs:     0 expanded_x, 1 expanded_scale, 2 expert_cumsum_matrix
    //   outputs:    3 recv_x, 4 recv_scale,
    //               5 local_expert_cumsum, 6 local_active_experts
    //   workspace:  7 comm_shmem (sync prefix, X, aligned scale payload)
    if (ios == nullptr || args == nullptr) {
        return;
    }

    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    __gm__ uint8_t *expandedX = reinterpret_cast<__gm__ uint8_t *>(io[0]);
    __gm__ uint8_t *expandedScale = reinterpret_cast<__gm__ uint8_t *>(io[1]);
    __gm__ int64_t *cumsumMatrix = reinterpret_cast<__gm__ int64_t *>(io[2]);
    __gm__ uint8_t *recvX = reinterpret_cast<__gm__ uint8_t *>(io[3]);
    __gm__ uint8_t *recvScale = reinterpret_cast<__gm__ uint8_t *>(io[4]);
    __gm__ int64_t *localExpertCumsum = reinterpret_cast<__gm__ int64_t *>(io[5]);
    __gm__ int32_t *localActiveExperts = reinterpret_cast<__gm__ int32_t *>(io[6]);
    __gm__ uint8_t *commShmem = reinterpret_cast<__gm__ uint8_t *>(io[7]);
    const __gm__ mk::operators::MoeDispatchTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::MoeDispatchTilingData *>(args);
    __gm__ uint8_t *stageX = commShmem + mk::operators::moe_ep::kSyncBytes;
    __gm__ uint8_t *stageScale = commShmem + tiling->stageScaleOffset;
    __gm__ int32_t *syncShmem = reinterpret_cast<__gm__ int32_t *>(commShmem);
    if (tileNum != tiling->rankSize) {
        return;
    }

    MoeDispatch::Run(
        expandedX,
        expandedScale,
        cumsumMatrix,
        recvX,
        recvScale,
        localExpertCumsum,
        localActiveExperts,
        stageX,
        stageScale,
        syncShmem,
        tiling,
        tileIdx);
}

extern "C" __global__ __aicore__ void moe_dispatch()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_dispatch_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
