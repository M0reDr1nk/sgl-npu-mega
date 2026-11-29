#ifdef ENABLE_PLATFORM_A3
//
// Created by x00464572 on 2025/11/20.
//

#ifndef ALLREDUCE_TILING_H
#define ALLREDUCE_TILING_H
#include <cstdint>

struct AllReduceTilingData {
    uint32_t len;
    uint32_t rank;
    uint32_t rankSize;
};
#endif //ALLREDUCE_TILING_H

#else
//
// Created by x00464572 on 2025/11/20.
//

#ifndef ALLREDUCE_TILING_H
#define ALLREDUCE_TILING_H
#include <cstdint>

constexpr uint32_t ALL_REDUCE_SYNC_FLAG_STRIDE = 16;

struct AllReduceTilingData {
    uint32_t len;
    uint32_t rowSize;
    uint32_t rank;
    uint32_t rankSize;
    uint32_t useDoubleBank;
    uint32_t onehotColumns;
};

// RSAG scatters one PE's shard (shardRows = M/rankSize rows) over rankSize
// tiles, split as evenly as possible: the first (shardRows % rankSize) tiles
// take one extra row. Host tiling (irregular tile sizes) and the scatter
// kernel must agree, so both use these helpers.
// shardRows >= rankSize is required: irregular splits must be positive, and
// every tile participates in the tile<->PE readiness handshake, so M >=
// rankSize**2 (= 64 for TP8).
#if defined(__CCE_AICORE__)
#define MK_RSAG_TILE_FN __aicore__ __attribute__((always_inline)) inline
#else
#define MK_RSAG_TILE_FN inline
#endif

MK_RSAG_TILE_FN uint32_t RsagScatterTileRows(
    uint32_t shardRows, uint32_t rankSize, uint32_t tileI)
{
    return shardRows / rankSize + (tileI < shardRows % rankSize ? 1u : 0u);
}

MK_RSAG_TILE_FN uint32_t RsagScatterTileRowOffset(
    uint32_t shardRows, uint32_t rankSize, uint32_t tileI)
{
    const uint32_t extraTiles = shardRows % rankSize;
    return tileI * (shardRows / rankSize) + (tileI < extraTiles ? tileI : extraTiles);
}

#undef MK_RSAG_TILE_FN
#endif //ALLREDUCE_TILING_H
#endif
