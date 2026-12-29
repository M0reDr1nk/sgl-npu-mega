#ifndef PACK_SCATTER_DSA_INDEX_K_FOLD_TILING_H
#define PACK_SCATTER_DSA_INDEX_K_FOLD_TILING_H

#include <cstdint>

namespace mk::operators {

constexpr uint32_t kPackScatterDsaIndexKFoldMaxRows = 256;
constexpr uint32_t kPackScatterDsaIndexKFoldDmaAlign = 32;

#pragma pack(1)
struct PackScatterDsaIndexKFoldTilingData {
    uint32_t rows;       // tokens in this step
    uint32_t numSlots;   // total slots in both caches
    uint32_t kBytes;     // 128 (FP8 payload bytes per row)
    uint32_t scaleBytes; // 4
    uint32_t slotIsI64;  // 1 if slot_mapping is int64, 0 if int32
    uint32_t blocks;     // active AIV cores
    uint32_t fold;       // 1 = apply the Hadamard rotation, 0 = input already rotated
};
#pragma pack()

}  // namespace mk::operators

#endif  // PACK_SCATTER_DSA_INDEX_K_FOLD_TILING_H
