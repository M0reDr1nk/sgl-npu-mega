#pragma once
#include <cstdint>

namespace TileOps {

// Tiling data for dynamic MX quant — TailAxis path (blockSize=32, axis=-1).
// Mirrors ops-nn DynamicMxQuantTailAxisTilingData with totalTiles prepended
// for megakernel mk_impl dispatch (args_ptr[0] = totalTiles convention).
struct DynamicMxQuantTilingData {
    uint64_t totalTiles{0};        // must be first: mk_impl reads args_ptr[0] as tile count
    int64_t tilingKey{0};
    int64_t ubSize{0};
    int64_t roundMode{0};
    int64_t blockSize{0};
    int64_t totalCoreNum{0};
    int64_t usedCoreNum{0};
    int64_t rowTileNum{0};           // row direction core split count
    int64_t colTileNum{0};           // col direction core split count
    int64_t rowNum{1};               // flattened pre-axis dim size
    int64_t colNum{1};               // last dim size (= K)
    int64_t colNormalBlockNum{0};    // col direction 256-element blocks per normal tile
    int64_t colTailLen{0};           // col direction tail length (last col tile)
    int64_t rowNormalBlockNum{0};    // row direction 1-row blocks per normal tile
    int64_t rowTailLen{0};           // row direction tail length (last row tile)
    int64_t maxUbBlockNum{0};        // max 32-element blocks that fit in UB
    float dstTypeMax{0.0f};
    float invDstTypeMax{0.0f};
};

} // namespace TileOps
