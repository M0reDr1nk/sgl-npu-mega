#include "pk_kernel_args.h"
#include "indexer_rope.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void indexer_rope_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileId = sysArgs->blockIdx;
    const uint16_t tileCount = sysArgs->blockDim;

    (void)tileCount;
    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    GM_ADDR position = reinterpret_cast<GM_ADDR>(io[0]);
    GM_ADDR query = reinterpret_cast<GM_ADDR>(io[1]);
    GM_ADDR key = reinterpret_cast<GM_ADDR>(io[2]);
    GM_ADDR cosSinCache = reinterpret_cast<GM_ADDR>(io[3]);
    GM_ADDR queryOut = reinterpret_cast<GM_ADDR>(io[4]);
    GM_ADDR keyOut = reinterpret_cast<GM_ADDR>(io[5]);
    const __gm__ mk::operators::IndexerRopeTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::IndexerRopeTilingData *>(args);

    indexer_rope_kernel::KernelIndexerRope op;
    op.Init(position, query, key, cosSinCache, queryOut, keyOut, tiling, tileId);
    op.Process();
}

extern "C" __global__ __aicore__ void indexer_rope()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    indexer_rope_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
