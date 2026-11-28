#include "register_moe_gating_topk_softmax.h"
#include "op_host/moe_gating_top_k_softmax_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeGatingTopKSchema() {
    using namespace blade;
    const int topk = 8;
    auto op = schemaBuilder("moe_gating_topk_softmax")
        .inputs("gating")
        .outputs("out", "indicesOut", "sourceRowsOut");
    op.output("out").like(op.input("gating")).shape({dim("gating", 0) * cst(topk)}).poolHint(MemoryPool::Recyclable);
    op.output("indicesOut").like(op.input("gating")).shape({dim("gating", 0), cst(topk)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("sourceRowsOut").like(op.input("gating")).shape({dim("gating", 0), cst(topk)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.outputTile("out")
        .tileDims("mn")
        .reads("gating", {axismap::all(), axismap::all()});
    op.outputTile("indicesOut")
        .tileDims("m","n")
        .reads("gating", {axismap::all(), axismap::all()});
    op.outputTile("sourceRowsOut")
        .tileDims("m","n")
        .reads("gating", {axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> MoeGatingTopKTilingFunc(
    const OpTilingContext &ctx,
    MoeGatingTopKOpArgs &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    uint32_t row = static_cast<uint32_t>(inputShape[0]);
    uint32_t col = static_cast<uint32_t>(inputShape[1]);

    uint32_t k = static_cast<uint32_t>(ctx.attrs.get<int64_t>("k", 1));

    constexpr uint32_t UB_SIZE = 192 * 1024;
    constexpr uint32_t DEFAULT_CORE_NUM = 8;
    tilingData = DoOpTiling(row, col, k, UB_SIZE, DEFAULT_CORE_NUM);

    std::vector<std::vector<int64_t>> splitsByDimM, splitsByDimMN;
    std::vector<int64_t> mnSplits, mSplits, nSplits;
    for (uint32_t i = 0; i < tilingData.blockNum - 1; i++) {
        mnSplits.push_back(static_cast<int64_t>(tilingData.blockFormer * tilingData.k));
    }
    mnSplits.push_back(static_cast<int64_t>(tilingData.blockTail * tilingData.k));
    splitsByDimMN.push_back(mnSplits);

    for (uint32_t i = 0; i < tilingData.blockNum - 1; i++) {
        mSplits.push_back(tilingData.blockFormer);
        nSplits.push_back(tilingData.k);
    }
    mSplits.push_back(tilingData.blockTail);
    nSplits.push_back(tilingData.k);

    splitsByDimM.push_back(mSplits);
    splitsByDimM.push_back(nSplits);
    std::vector<TileSize>tiles;

    tiles.push_back(blade::TileSize{"out", splitsByDimMN});
    tiles.push_back(blade::TileSize{"indicesOut", splitsByDimM});
    tiles.push_back(blade::TileSize{"sourceRowsOut", splitsByDimM});

    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_gating_topk_softmax,
    mk::operators::MoeGatingTopKOpArgs,
    mk::operators::defineMoeGatingTopKSchema,
    mk::operators::MoeGatingTopKTilingFunc,
    {
        "moe_gating_topk_softmax", "moe_gating_topk_softmax", "./operators/moe_gating_topk_softmax/kernel/moe_gating_topk_softmax.cpp", blade::TileOpTypeVector,
    }
);
