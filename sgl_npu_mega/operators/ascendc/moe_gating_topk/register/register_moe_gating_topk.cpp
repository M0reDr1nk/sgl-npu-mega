#include "register_moe_gating_topk.h"
#include "op_host/moe_gating_top_k_tiling.h"
#include "op_host/moe_gating_top_k_tiling_arch35.h"
#include "blade.h"

#include <stdexcept>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeGatingTopKSchema() {
    using namespace blade;
    auto op = schemaBuilder("moe_gating_topk")
        .inputs("x", "bias", "workspace")
        .outputs("y", "expertIdx", "out");
    op.output("y").shape({dim("x", 0), attr("k")}).dtype(DType::F32).poolHint(MemoryPool::Recyclable);
    op.output("expertIdx").shape({dim("x", 0), attr("k")}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("out").like(op.input("x")).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> MoeGatingTopKTilingFunc(
    const OpTilingContext &ctx,
    MoeGatingTopKOpArgs &tilingData) {

    if (ctx.inputs.size() != 3) {
        throw std::runtime_error("moe_gating_topk expects three inputs");
    }
    const auto &inputShape = ctx.inputs[0].shape;
    if (inputShape.size() != 2 ||
        ctx.inputs[1].shape.size() != 1 ||
        ctx.inputs[2].shape != inputShape ||
        ctx.inputs[0].dtype != DType::F32 ||
        ctx.inputs[1].dtype != DType::F32 ||
        ctx.inputs[2].dtype != DType::F32) {
        throw std::runtime_error(
            "moe_gating_topk expects x[M,E], bias[E], workspace[M,E] F32");
    }
    int64_t row = static_cast<int64_t>(inputShape[0]);
    int64_t col = static_cast<int64_t>(inputShape[1]);

    int64_t k = ctx.attrs.get<int64_t>("k", 8);
    int64_t coreNum = ctx.attrs.get<int64_t>("coreNum", 8);
    int64_t addBias = ctx.attrs.get<int64_t>("addBias", 1);
    int64_t kGroup = ctx.attrs.get<int64_t>("kGroup", 1);
    int64_t groupCount = ctx.attrs.get<int64_t>("groupCount", 1);
    int64_t groupSelectMode = ctx.attrs.get<int64_t>("groupSelectMode", 1);
    int64_t renorm = ctx.attrs.get<int64_t>("renorm", 0);
    int64_t normType = ctx.attrs.get<int64_t>("normType", 1);
    int64_t outFlag = ctx.attrs.get<int64_t>("outFlag", 0);
    int64_t hashFlag = ctx.attrs.get<int64_t>("hashFlag", 0);

    if (row <= 0 || col <= 0 || col > MAX_EXPERT_COUNT ||
        k <= 0 || k > col || coreNum <= 0 ||
        ctx.inputs[1].shape[0] != col || groupCount <= 0 ||
        col % groupCount != 0 || kGroup <= 0 || kGroup > groupCount ||
        (groupSelectMode != GROUP_SELECT_MODE_MAX &&
            groupSelectMode != GROUP_SELECT_MODE_SUM) ||
        (renorm != RENORM_NO && renorm != RENORM_L1) ||
        normType < NORM_TYPE_SOFTMAX || normType > NORM_TYPE_SOFTPLUS ||
        (outFlag != OUT_FLAG_FALSE && outFlag != OUT_FLAG_TRUE) ||
        (hashFlag != 0 && hashFlag != 1) ||
        (hashFlag == 1 && k > MAX_K_FOR_HASH)) {
        throw std::runtime_error("invalid shape or attributes for moe_gating_topk");
    }

    tilingData = DoOpTiling(row, col, k, addBias, kGroup, groupCount, groupSelectMode, renorm, normType, outFlag, hashFlag, coreNum);

    std::vector<std::vector<int64_t>> splitsByDimMN, splitsByDimMK;
    std::vector<int64_t> mSplits, nSplits, kSplits;

    for (uint32_t i = 0; i < tilingData.needCoreNum - 1; i++) {
        mSplits.push_back(static_cast<int64_t>(tilingData.perCoreRowCount));
        nSplits.push_back(tilingData.k);
        kSplits.push_back(col);
    }
    mSplits.push_back(static_cast<int64_t>(tilingData.lastCoreRowCount));
    nSplits.push_back(tilingData.k);
    kSplits.push_back(col);

    splitsByDimMN.push_back(mSplits);
    splitsByDimMN.push_back(nSplits);
    splitsByDimMK.push_back(mSplits);
    splitsByDimMK.push_back(kSplits);
    std::vector<TileSize>tiles;

    tiles.push_back(blade::TileSize{"y", splitsByDimMN});
    tiles.push_back(blade::TileSize{"expertIdx", splitsByDimMN});
    tiles.push_back(blade::TileSize{"out", splitsByDimMK});

    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_gating_topk,
    mk::operators::MoeGatingTopKOpArgs,
    mk::operators::defineMoeGatingTopKSchema,
    mk::operators::MoeGatingTopKTilingFunc,
    {
        "moe_gating_topk", "moe_gating_topk", "./operators/moe_gating_topk/kernel/moe_gating_topk.cpp", blade::TileOpTypeVector,
    }
);
