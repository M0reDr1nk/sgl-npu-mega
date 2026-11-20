#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace mk::operators::detail {

// Host-only policy for coarse, repeated-output GEMMs whose device kernel
// processes block indices tileId, tileId + tileCount, ... . Never apply this
// to kernels that interpret tileId as a single spatial tile.
inline uint64_t matmulDispatchTileLimit() {
    const char *value = std::getenv("MK_MATMUL_MAX_TILES");
    if (value == nullptr) return 32;
    if (*value == '\0') {
        throw std::invalid_argument("MK_MATMUL_MAX_TILES must be an integer in [0, 65535]");
    }
    uint64_t limit = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument("MK_MATMUL_MAX_TILES must be an integer in [0, 65535]");
        }
        limit = limit * 10 + static_cast<unsigned>(*p - '0');
        if (limit > 65535) {
            throw std::invalid_argument("MK_MATMUL_MAX_TILES must be an integer in [0, 65535]");
        }
    }
    return limit;  // 0 preserves the original tiling for A/B measurements.
}

inline uint64_t matmulDispatchTiles(uint64_t originalTiles, const char *op,
                                    uint64_t m, uint64_t n, uint64_t k) {
    const uint64_t limit = matmulDispatchTileLimit();
    const uint64_t tiles = limit == 0 ? originalTiles : std::min(originalTiles, limit);
    // if (tiles != originalTiles) {
    //     std::clog << "[mk][matmul-dispatch] " << op << " M=" << m
    //               << " N=" << n << " K=" << k << " tiles=" << originalTiles
    //               << "->" << tiles << '\n';
    // }
    return tiles;
}

} // namespace mk::operators::detail
