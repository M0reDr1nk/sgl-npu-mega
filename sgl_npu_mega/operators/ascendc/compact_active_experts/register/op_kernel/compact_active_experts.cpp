#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/compact_active_experts_tiling.h"

namespace {

template <typename CountT>
__aicore__ inline void CompactActiveExperts(
    GM_ADDR counts,
    GM_ADDR activeExperts,
    uint32_t numExperts,
    uint16_t tileId) {
    if (tileId != 0) {
        return;
    }

    AscendC::GlobalTensor<CountT> countsGm;
    AscendC::GlobalTensor<int32_t> activeExpertsGm;
    countsGm.SetGlobalBuffer(reinterpret_cast<__gm__ CountT *>(counts), numExperts);
    activeExpertsGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t *>(activeExperts), numExperts + 1);

    if (numExperts == 0) {
        activeExpertsGm.SetValue(0, 0);
        return;
    }

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<CountT> countsLocal =
        ubAllocator.Alloc<AscendC::TPosition::VECIN, CountT>(numExperts);
    AscendC::LocalTensor<int32_t> activeExpertsLocal =
        ubAllocator.Alloc<AscendC::TPosition::VECOUT, int32_t>(numExperts + 1);

    AscendC::DataCopyParams countsCopyParams{
        1, static_cast<uint16_t>(numExperts * sizeof(CountT)), 0, 0};
    AscendC::DataCopyPadParams countsPadParams{false, 0, 0, 0};
    AscendC::DataCopyPad(countsLocal, countsGm, countsCopyParams, countsPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();

    uint32_t activeCount = 0;
    for (uint32_t expert = 0; expert < numExperts; ++expert) {
        if (countsLocal.GetValue(expert) > static_cast<CountT>(0)) {
            activeExpertsLocal.SetValue(++activeCount, static_cast<int32_t>(expert));
        }
    }
    activeExpertsLocal.SetValue(0, static_cast<int32_t>(activeCount));

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyParams activeCopyParams{
        1, static_cast<uint16_t>((activeCount + 1) * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(activeExpertsGm, activeExpertsLocal, activeCopyParams);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" __attribute__((noinline)) __aicore__ void compact_active_experts_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileId = sysArgs->blockIdx;
    const uint16_t tileCount = sysArgs->blockDim;

    (void)tileCount;
    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    GM_ADDR counts = reinterpret_cast<GM_ADDR>(io[0]);
    GM_ADDR activeExperts = reinterpret_cast<GM_ADDR>(io[1]);
    const __gm__ mk::operators::CompactActiveExpertsTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::CompactActiveExpertsTilingData *>(args);

    if (tiling->dtypeSize == 8) {
        CompactActiveExperts<int64_t>(counts, activeExperts, tiling->numExperts, tileId);
    } else {
        CompactActiveExperts<int32_t>(counts, activeExperts, tiling->numExperts, tileId);
    }
}

extern "C" __global__ __aicore__ void compact_active_experts() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    compact_active_experts_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
