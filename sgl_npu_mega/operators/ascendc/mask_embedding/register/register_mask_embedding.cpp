#include "register_mask_embedding.h"
#include "op_host/mask_embedding_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMaskEmbeddingSchema() {
    using namespace blade;
    // 词表掩码算子 (MaskEmbedding)
    // 对每个词元的 token-id(idx) 计算 原始词表区间 / 新增词表区间 掩码,
    // 并在命中时做偏移: y = (idx - offset) * in_vocab, mask = in_vocab ? 1 : 0。
    // 输入: x(INT64, [M, numCol]); 输出: y(INT64, [M, numCol]) + mask(U8, [M, numCol])
    auto op = schemaBuilder("mask_embedding")
        .inputs("x")
        .outputs("y", "mask");

    op.output("y")
        .like(op.input("x"))
        .shape({ dim("x", 0), dim("x", 1) })
        .poolHint(MemoryPool::Recyclable);

    op.output("mask")
        .dtype(DType::U8)
        .shape({ dim("x", 0), dim("x", 1) })
        .poolHint(MemoryPool::Recyclable);

    // 每个输出 tile = [1, numCol] (一行), 读取 x 的同一行 (整行)。
    // mask 输出同样按行读取 x。
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", { axismap::dim("m"), axismap::all() });
    op.outputTile("mask")
        .tileDims("m", "n")
        .reads("x", { axismap::dim("m"), axismap::all() });

    // 保留 reads 参与细粒度调度 (仿 index/add/masked_fill, 不 coarse())

    return op;
}

std::vector<blade::TileSize> MaskEmbeddingTilingFunc(
    const OpTilingContext &ctx,
    MaskEmbeddingTilingData &tilingData) {

    const auto &xShape = ctx.inputs[0].shape;
    uint32_t M = (xShape.size() >= 1) ? static_cast<uint32_t>(xShape[0]) : 1;
    uint32_t numCol = (xShape.size() >= 2) ? static_cast<uint32_t>(xShape[1]) : 1;
    if (M == 0) M = 1;
    if (numCol == 0) numCol = 1;

    // 词表区间参数从 attribute 读入 (与 equal 的 scalar_value 同款 attr 传递)
    int64_t org_vocab_start_index   = ctx.attrs.get<int64_t>("org_vocab_start_index", 0);
    int64_t org_vocab_end_index     = ctx.attrs.get<int64_t>("org_vocab_end_index", 0);
    int64_t num_org_vocab_padding   = ctx.attrs.get<int64_t>("num_org_vocab_padding", 0);
    int64_t added_vocab_start_index = ctx.attrs.get<int64_t>("added_vocab_start_index", 0);
    int64_t added_vocab_end_index   = ctx.attrs.get<int64_t>("added_vocab_end_index", 0);

    // 新增词表偏移量: 与 vLLM 参考实现 get_masked_input_and_mask 保持一致
    //   added_offset = added_start - (org_end - org_start) - padding
    int64_t added_offset_val = added_vocab_start_index -
                               (org_vocab_end_index - org_vocab_start_index) -
                               num_org_vocab_padding;

    tilingData.numCol = numCol;
    tilingData.blockFactor = 1;  // 每个 tile 处理一行
    tilingData.org_vocab_start_index   = static_cast<int64_t>(org_vocab_start_index);
    tilingData.org_vocab_end_index     = static_cast<int64_t>(org_vocab_end_index);
    tilingData.added_vocab_start_index = static_cast<int64_t>(added_vocab_start_index);
    tilingData.added_vocab_end_index   = static_cast<int64_t>(added_vocab_end_index);
    tilingData.added_offset_val        = static_cast<float>(added_offset_val);
    tilingData.org_vocab_start_index_float = static_cast<float>(org_vocab_start_index);

    // 每个 tile = 一行 [1, numCol] → M 个 tile, kernel 按 tId(=tileId) 取当前行号。
    // 注意: numCol 可能不是 32B 对齐的整数倍, 但 kernel 用 DataCopyPad + blockLen
    // (按字节, 逐行整块拷贝) 处理尾巴, 与原实现行为一致。
    return {
        TileSize{ "y",    std::vector<int64_t>{ 1, static_cast<int64_t>(numCol) } },
        TileSize{ "mask", std::vector<int64_t>{ 1, static_cast<int64_t>(numCol) } },
    };
}

} // namespace mk::operators

MK_DEFINE_OP(mask_embedding,
    mk::operators::MaskEmbeddingTilingData,
    mk::operators::defineMaskEmbeddingSchema,
    mk::operators::MaskEmbeddingTilingFunc,
    {
        "mask_embedding",
        "mask_embedding",
        "./operators/mask_embedding/op_kernel/mask_embedding.cpp",
        blade::TileOpTypeVector,
    });
