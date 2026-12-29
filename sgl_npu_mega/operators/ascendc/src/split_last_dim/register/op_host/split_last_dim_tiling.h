#pragma once

#include <cstdint>

namespace mk::operators {

constexpr uint32_t kSplitLastDimDmaAlign = 32;
constexpr uint32_t kSplitLastDimMaxRowBytes = 16384;
constexpr uint32_t kSplitLastDimUbHalfBytes = 32768;

#pragma pack(1)
struct SplitLastDimTilingData {
    uint32_t rows;
    uint32_t totalBytes;
    uint32_t firstBytes;
    uint32_t secondBytes;
    uint32_t blocks;
};
#pragma pack()

}  // namespace mk::operators
