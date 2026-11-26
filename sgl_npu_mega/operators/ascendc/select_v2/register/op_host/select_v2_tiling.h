#ifndef SELECT_V2_TILING_H
#define SELECT_V2_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// SelectV2 (SWhere): out[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
// 输入: cond(BOOL/U8, [M]) + true_val(T, [M, inner]) + false_val(T, [M, inner])
// 输出: y(T, [M, inner]), T 支持 INT32 / BF16
struct SelectV2TilingData {
    uint32_t m;            // 行数 (cond 长度, 如 256)
    uint32_t inner;        // 列数 (如 6144)
    uint32_t rowBlock;     // 每个核处理的行数
    uint32_t numCore;      // 实际使用的核数
    uint32_t maxChunk;     // 行内一次处理的元素数 (UB/uint16 blockLen 限制)
    uint32_t dtypeKey;     // 数据类型: 1=INT32, 2=BF16
    uint32_t elementSize;  // 每个数据元素的字节数 (4=I32, 2=BF16)
};

} // namespace mk::operators

#endif
