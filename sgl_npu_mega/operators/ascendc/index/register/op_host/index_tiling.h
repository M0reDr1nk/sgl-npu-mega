#ifndef INDEX_TILING_H
#define INDEX_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// Index (aclnnIndex_IndexAiCore_Index) - 仿参考 index/index 的 4 输入签名:
//   x(INT32/BF16, [D, inner...]) + indexed_sizes(INT64, [rank]) +
//   indexed_strides(INT64, [rank]) + indices(INT32/INT64, [M])
//   -> y(与 x 同 dtype, [M] + x.shape[1:])
//
// 语义: 对 x 的第 0 维做 index_select(advanced index)，y[m][...] = x[indices[m]][...]。
// 对应参考实现中 "单个 indexed 维 (dim0), indexed_sizes[0]==1" 的情形。
struct IndexTilingData {
    uint64_t xSize;                 // x 总元素数 = D * inner
    uint64_t dimSize;               // x 第 0 维大小 D（被索引维）
    uint64_t inner;                 // 每个输出行元素数 = x.size / x[0]
    uint64_t mSize;                 // indices 元素个数 M = 输出行数
    uint32_t numCore;               // 实际使用的核数
    uint64_t perCoreElements;       // 前 (numCore - lastCore) 个核处理的输出行数
    uint64_t lastCoreElements;      // 尾部核数量（每个 +1 行）
    uint64_t maxChunk;              // 单次拷入 UB 的行内元素数上限（行内分块）
    uint32_t indicesDtypeSize;      // indices 元素字节数 (4=I32, 8=I64)
    uint32_t inputDtypeKey;         // x/y 数据类型: 1=INT32, 2=BF16
    uint32_t supportNegative;       // 是否支持负索引 (1=是)
};

} // namespace mk::operators

#endif
