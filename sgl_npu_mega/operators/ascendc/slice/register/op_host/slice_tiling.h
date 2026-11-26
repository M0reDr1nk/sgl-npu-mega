#ifndef SLICE_TILING_H
#define SLICE_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
struct SliceTilingData {
    uint32_t totalRows;         // 总行数 M
    uint32_t xColStride;        // 输入列数 N
    uint32_t blockRows;         // 每个核处理的行数
    uint32_t splitLen1;         // 第一个输出的列数
    uint32_t splitLen2;         // 第二个输出的列数
    uint32_t dtypeKey;          // 数据类型
};

} // namespace mk::operators

#endif