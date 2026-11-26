#ifndef MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H
#define MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H

// Host-only shared (b, n) grid for matmul_rope_cast and matmul_rope.
// Both halves must agree on tBs/tNumHead so tId -> (startT, startN) lines up
// and the workSpace producer/consumer tile regions match.

#include "../../common/tile_metric.h"
#include "matmul_rope_tiling.h"

namespace mk::operators {

using namespace blade;
// MatmulQ runs a tile's whole token axis as one mma problem, so tBs is
// bounded by on-chip capacity (not just core count):
//   L0C (binding): Align(tBs,16) * baseN(128) * 4B <= 64KB ping -> tBs <= 128
//   L0A:           Align(tBs,16) * baseK(<=128) * 2B <= 32KB ping
//   L1A:           Align(tBs,16) * kL1StepSize(64) * 2B <= 128KB
inline constexpr uint32_t kMatmulRopeMaxTileBs = 128;

inline void FillMatmulRopeTileGrid(matmulRope::MatmulRopeTilingData &tilingData) {
    const auto tileInfo =
        tile2DMesh(static_cast<int32_t>(tilingData.bs),
            static_cast<int32_t>(tilingData.numHead),
            CORE_NUM);
    tilingData.tBs = tilingData.bs / static_cast<uint32_t>(tileInfo.first);
    if (tilingData.tBs > kMatmulRopeMaxTileBs) {
        tilingData.tBs = kMatmulRopeMaxTileBs;
    }
    tilingData.tNumHead = tilingData.numHead / static_cast<uint32_t>(tileInfo.second);
}

}  // namespace mk::operators

#endif  // MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H
