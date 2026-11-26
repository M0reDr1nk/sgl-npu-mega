#ifndef ABS_TILING_H
#define ABS_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
struct AbsTilingData {
    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t blockRows;
    uint32_t dtypeSize;
    uint32_t dtypeKey;   // 0=float, 1=int32
};

} // namespace mk::operators

#endif