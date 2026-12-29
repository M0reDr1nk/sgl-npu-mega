#ifndef PACK_SCATTER_DSA_INDEX_K_TILING_H
#define PACK_SCATTER_DSA_INDEX_K_TILING_H

#include <cstdint>

namespace mk::operators {

constexpr uint32_t kPackScatterDsaIndexKMaxRows = 256;
constexpr uint32_t kPackScatterDsaIndexKDmaAlign = 32;

#pragma pack(1)
struct PackScatterDsaIndexKTilingData {
    uint32_t rows;       // tokens in this step
    uint32_t numSlots;   // total slots in both caches
    uint32_t kBytes;     // 128
    uint32_t scaleBytes; // 4
    uint32_t slotIsI64;  // 1 if slot_mapping is int64, 0 if int32
    uint32_t blocks;     // active AIV cores
};
#pragma pack()

}  // namespace mk::operators

#endif  // PACK_SCATTER_DSA_INDEX_K_TILING_H
