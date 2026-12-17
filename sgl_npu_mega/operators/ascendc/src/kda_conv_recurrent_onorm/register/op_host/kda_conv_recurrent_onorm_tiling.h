#pragma once

#include <cstdint>

namespace mk::operators {
struct KdaChainTiling {
    uint32_t batch;
    uint32_t width;
    uint32_t convSlots;
    uint32_t stateSlots;
    uint32_t betaFp32;
};
}  // namespace mk::operators
