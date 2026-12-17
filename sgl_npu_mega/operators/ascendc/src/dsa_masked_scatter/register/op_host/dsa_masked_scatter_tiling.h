#pragma once

#include <cstdint>

namespace mk::operators {
constexpr uint32_t kDsaScatterMaxRows = 128;
constexpr uint32_t kDsaScatterMaxRowBytes = 4096;

struct DsaMaskedScatterTiling {
    uint32_t rows;
    uint32_t slots;
    uint32_t rowBytes;
    uint32_t indexBytes;
    uint32_t protectZero;
};
}  // namespace mk::operators
