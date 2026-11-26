#ifndef CUMSUM_TILING_H
#define CUMSUM_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
struct CumsumTilingData {
    uint32_t totalElements;   // 总元素数
    uint32_t dtypeSize;       // 数据类型大小 (4 for int32, 8 for int64)
    uint32_t blockRows;       // 每个核处理的元素数
    uint32_t isReverse;       // 是否反向累加 (0: 正向, 1: 反向)
    uint32_t isExclusive;     // 是否 exclusive (0: 包含当前元素, 1: 不包含)
    uint32_t axis;            // 累加维度 (0: 行, 1: 列)
    uint32_t dims;            // 输入维度数
};

} // namespace mk::operators

#endif // CUMSUM_TILING_H