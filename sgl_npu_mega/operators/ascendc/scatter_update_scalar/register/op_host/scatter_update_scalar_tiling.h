#ifndef SCATTER_UPDATE_SCALAR_TILING_H
#define SCATTER_UPDATE_SCALAR_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// scatter_update_scalar：indices 为一个数（attr 标量，不是 tensor），
// 选中 data 的第一维（一行），把 updates 单行整行替换进 data[index, :]。
// 输入: data(M, N) + updates(1, N)   输出: y(M, N)，与 data 共享 GM（in-place）。
struct ScatterUpdateScalarTilingData {
    uint32_t totalRows;    // data 总行数 M
    uint32_t rowSize;      // 每行大小 N
    uint32_t dtypeSize;    // 数据类型大小
    uint32_t dtypeKey;     // 数据类型 key: 1=FP8/int8, 2=bf16, 3=float32, 4=int64
    uint32_t isFp8;        // 是否是 FP8
    uint32_t numCores;     // 实际使用的核数（单行更新 → 1）
    int64_t  index;        // 标量索引（attr `index`）
};

} // namespace mk::operators

#endif
