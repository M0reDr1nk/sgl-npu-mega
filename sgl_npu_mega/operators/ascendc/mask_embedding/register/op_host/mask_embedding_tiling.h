#ifndef MASK_EMBEDDING_TILING_H
#define MASK_EMBEDDING_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
// MaskEmbedding: 词表掩码算子
// 对每个词元(行)的 token id(idx, 列)计算:
//   in_org(idx)   = (idx >= org_vocab_start_index) && (idx < org_vocab_end_index)
//   in_added(idx) = (idx >= added_vocab_start_index) && (idx < added_vocab_end_index)
//   in_vocab(idx) = in_org(idx) || in_added(idx)
//   y[idx]    = (idx - (in_org*org_start + in_added*added_offset_val)) * in_vocab(idx)
//   mask[idx] = in_vocab(idx) ? 1 : 0
// 输入: x(INT64, [M, numCol]); 输出: y(INT64, [M, numCol]) + mask(U8, [M, numCol])
//
// 说明: GM 地址不放在 tiling 里(原结构顶部的 InputX/OutputY/vocab_mask 指针字段),
//       由 megakernel 框架通过 ios 注入 (inputs -> outputs), kernel 入口按序取址。
//       此结构只保留 kernel Init 需要的标量参数, trivially copyable,
//       经 register_*.cpp 的 MK_DEFINE_OP 整体 memcpy 到 args。
struct MaskEmbeddingTilingData {
    uint32_t numCol;                       // 词表维度 (每个词元的 token-id 数)
    uint32_t blockFactor;                  // 每核行数 (=1: 每个 tile 一行, 与原 blockFactor 语义一致)
    int64_t org_vocab_start_index;         // 原始词表起始索引
    int64_t org_vocab_end_index;           // 原始词表结束索引
    int64_t added_vocab_start_index;       // 新增词表起始索引
    int64_t added_vocab_end_index;         // 新增词表结束索引
    float added_offset_val;                // 新增词表偏移值 (计算: added_start - org_end - org_start - padding)
    float org_vocab_start_index_float;     // 原始词表起始索引 (float, 供标量乘法)
};

} // namespace mk::operators

#endif
