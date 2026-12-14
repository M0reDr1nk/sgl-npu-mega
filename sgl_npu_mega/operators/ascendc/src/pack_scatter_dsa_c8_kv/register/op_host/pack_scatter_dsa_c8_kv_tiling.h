#ifndef PACK_SCATTER_DSA_C8_KV_TILING_H
#define PACK_SCATTER_DSA_C8_KV_TILING_H

#include <cstdint>

namespace mk::operators {

// One DSA C8 KV record: 512B FP8 latent | 128B BF16 rope | 16B FP32 scales.
constexpr uint32_t kPackScatterDsaC8MaxRows = 256;
constexpr uint32_t kPackScatterDsaC8DmaAlign = 32;

#pragma pack(1)
struct PackScatterDsaC8KvTilingData {
    uint32_t rows;         // tokens in this step
    uint32_t numSlots;     // total slots in kv_cache
    uint32_t latentBytes;  // 512
    uint32_t ropeBytes;    // 128
    uint32_t scaleBytes;   // 16
    uint32_t recordBytes;  // 656 (latentBytes + ropeBytes + scaleBytes)
    uint32_t slotIsI64;    // 1 if slot_mapping is int64, 0 if int32
    uint32_t blocks;       // active AIV cores
};
#pragma pack()

}  // namespace mk::operators

#endif  // PACK_SCATTER_DSA_C8_KV_TILING_H
