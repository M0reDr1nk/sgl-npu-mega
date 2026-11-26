#pragma once

#include <cstdint>

namespace mk::operators {

using namespace blade;
// GLM-5.2 DSA indexer RoPE.  The cache stores one compact row per position:
// [cos(32), sin(32)].  Each 128-wide Q/K head rotates its first 64 values and
// passes the remaining 64 NoPE values through unchanged.
struct IndexerRopeTilingData {
    uint64_t numTokens;
    uint64_t numQHeads;
    uint64_t numKHeads;
    uint64_t headDim;
    uint64_t ropeDim;
    uint64_t queryStride;
    uint64_t keyStride;
    uint64_t cacheStride;
};

} // namespace mk::operators
