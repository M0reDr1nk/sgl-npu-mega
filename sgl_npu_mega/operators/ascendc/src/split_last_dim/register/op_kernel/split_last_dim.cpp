#include "pk_kernel.h"
#include "split_last_dim.h"

extern "C" __attribute__((noinline)) __aicore__ void split_last_dim_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (args == nullptr || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ mk::operators::SplitLastDimTilingData *>(args);
    mk::operators::KernelSplitLastDim op;
    op.Init(
        reinterpret_cast<GM_ADDR>(ios[0]),
        reinterpret_cast<GM_ADDR>(ios[1]),
        reinterpret_cast<GM_ADDR>(ios[2]),
        tiling,
        lane,
        lanes);
    op.Process();
}

extern "C" __global__ __aicore__ void split_last_dim()
{
    split_last_dim_impl_v2(nullptr, nullptr, 0, 0);
}
