#ifndef ZEROS_LIKE_TILING_H
#define ZEROS_LIKE_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// ZerosLike: y[i] = 0   (与输入 x 同 shape/dtype，但不读取 x 的数据)
// 输入: x(INT32, [M, N])   输出: y(INT32, [M, N])  全零
struct ZerosLikeTilingData {
    uint32_t numElement;   // 输出总元素数 M*N
    uint32_t rows;         // 输出行数 M
    uint32_t inner;        // 每行元素数 N
    uint32_t blockRows;    // 每个核处理的行数
    uint32_t numCore;      // 实际使用的核数
};

} // namespace mk::operators

#endif
