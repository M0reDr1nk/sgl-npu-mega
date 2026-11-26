#pragma once
#include "blade.h"

namespace mk::operators {

using namespace blade;
// Must match the layout of ReshapeAndCacheTilingData (kernel-side struct).
// The kernel reads tiling args starting with 7 void* GM address fields
// (which are unused in MegaKernel since IO pointers come from ios[]),
// followed by the uint32_t tiling fields.
struct ReshapeAndCacheOpArgs {
    void *keyIn;        // placeholder: matches kernel struct layout
    void *valueIn;
    void *keyCacheIn;
    void *valueCacheIn;
    void *slotMapping;
    void *keyCacheOut;
    void *valueCacheOut;
    uint32_t numTokens;
    uint32_t numHeads;
    uint32_t headSizeK;
    uint32_t headSizeV;
    uint32_t typeByte;
    uint32_t tilingKey;
    uint32_t offsetK;
    uint32_t offsetV;
    uint32_t strideK;
    uint32_t strideV;
};

} // namespace mk::operators

MK_DECLARE_OP(reshape_and_cache_nd, 2);
