#ifndef EQUAL_TILING_H
#define EQUAL_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// Equal: out[i] = (x[i] == scalar) ? 1 : 0   (BOOL 输出，用 uint8 表示)
// 输入: x(INT32, [N]) + scalar_value(attr, INT32)   输出: y(U8/BOOL, [N])
struct EqualTilingData {
    uint32_t scalarValue;  // 第二个入参：标量数值（attribute，int64 转 uint32/int32 无符号化）
    uint32_t numElement;   // 输出/输入 x 的元素个数 N
    uint32_t blockSize;    // 每个核处理的元素数
    uint32_t numCore;      // 实际使用的核数

    // 注意: 四个字段均为 4B, struct 紧凑无 padding (sizeof==16, align==4),
    // 与 tiling 按 struct 整体 memcpy 到 args 的约定一致。
};

} // namespace mk::operators

#endif
