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

#include "../op_host/moe_combine_tiling.h"
#include "moe_combine.h"

extern "C" __attribute__((noinline)) __aicore__ void moe_combine_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileIdx = sysArgs->blockIdx;
    const uint16_t tileNum = sysArgs->blockDim;

    // inputs: 0 local_expert_output, 1 expert_cumsum_matrix
    // output: 2 returned_output
    // workspace: 3 comm_shmem (sync prefix, then BF16 output payload)
    if (ios == nullptr || args == nullptr) {
        return;
    }

    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    const __gm__ mk::operators::MoeCombineTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::MoeCombineTilingData *>(args);
    if (tileNum != tiling->rankSize) {
        return;
    }

    __gm__ uint8_t *commShmem = reinterpret_cast<__gm__ uint8_t *>(io[3]);
    MoeCombine::Run(
        reinterpret_cast<__gm__ uint8_t *>(io[0]),
        reinterpret_cast<__gm__ int64_t *>(io[1]),
        reinterpret_cast<__gm__ uint8_t *>(io[2]),
        commShmem + mk::operators::moe_ep::kSyncBytes,
        reinterpret_cast<__gm__ int32_t *>(commShmem),
        tiling,
        tileIdx);
}

extern "C" __global__ __aicore__ void moe_combine()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    moe_combine_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
