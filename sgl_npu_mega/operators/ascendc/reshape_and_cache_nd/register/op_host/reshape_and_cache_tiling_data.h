#ifndef RESHAPE_AND_CACHE_TILING_DATA_H_
#define RESHAPE_AND_CACHE_TILING_DATA_H_

#include <cstdint>

struct ReshapeAndCacheTilingData {
    void *keyIn;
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
#endif // RESHAPE_AND_CACHE_TILING_DATA_H_
