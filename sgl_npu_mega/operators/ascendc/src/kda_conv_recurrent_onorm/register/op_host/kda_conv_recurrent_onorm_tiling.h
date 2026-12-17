#pragma once

#include <cstdint>

namespace mk::operators {
// One logical tile per (batch row, head), capped at the 64 AIV lanes.
constexpr uint16_t kdaChainBlocks(uint32_t batch)
{
    return batch < 8 ? batch * 8 : 64;
}

struct KdaChainTiling {
    uint32_t batch;
    uint32_t width;
    uint32_t convSlots;
    uint32_t stateSlots;
    uint32_t betaFp32;
};

struct KdaChainDirectTiling {
    KdaChainTiling chain;
    uint32_t temporalSlots;
};
}  // namespace mk::operators
