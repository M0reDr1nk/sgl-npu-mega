#ifndef MOE_INIT_ROUTING_TILING_H
#define MOE_INIT_ROUTING_TILING_H

#include <cstdint>

namespace mk::operators {

// Legacy quadratic routing and share_rows stable counting sort have separate windows.
constexpr uint32_t kMoeInitRoutingLegacyMaxRoutes = 128;
constexpr uint32_t kMoeInitRoutingMaxRoutes = 512;
// Expert counts are produced four at a time; one group is 32 aligned bytes.
constexpr uint32_t kMoeInitRoutingGroupTile = 4;
// The kernel copies MX scale bytes verbatim; width / 32 bytes per row.
constexpr uint32_t kMoeInitRoutingScaleBlock = 32;
// AIV DMA requires 32-byte aligned lengths.
constexpr uint32_t kMoeInitRoutingDmaAlign = 32;

#pragma pack(1)
struct MoeInitRoutingTilingData {
    uint32_t rows;        // tokens in the input activation
    uint32_t width;       // hidden size, bytes per expanded activation row
    uint32_t topk;        // expert ids per token
    uint32_t experts;     // routed experts in the full expert space
    uint32_t routes;      // rows * topk
    uint32_t blocks;      // vector cores that receive a repeated tile
    uint32_t scaleBytes;  // width / 32, E8M0 bytes per activation row
    uint32_t groupTile;   // experts per count group
    uint32_t shareRows;   // reuse activation loads across aligned routes of a token
};
#pragma pack()

}  // namespace mk::operators

#endif  // MOE_INIT_ROUTING_TILING_H
