#include "pk_kernel.h"
#include "dsa_masked_scatter.h"

extern "C" __attribute__((noinline)) __aicore__ void dsa_masked_scatter_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (args == nullptr || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ mk::operators::DsaMaskedScatterTiling *>(args);
    if (tiling->indexBytes == sizeof(int64_t)) {
        mk::operators::dsa::Scatter<int64_t>(ios, tiling, lane, lanes);
    } else {
        mk::operators::dsa::Scatter<int32_t>(ios, tiling, lane, lanes);
    }
}

extern "C" __global__ __aicore__ void dsa_masked_scatter()
{
    dsa_masked_scatter_impl_v2(nullptr, nullptr, 0, 0);
}
