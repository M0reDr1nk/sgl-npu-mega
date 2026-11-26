#include <algorithm>
#include <stdexcept>

#include "register_swiglu_group_quant.h"
#include "op_host/swiglu_group_quant_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineSwigluGroupQuantSchema() {
    using namespace blade;
    int dim2 = 2;
    auto op = schemaBuilder("swiglu_group_quant")
        .inputs("x", "groupList", "expert_depend")
        .outputs("y", "yScale", "yOrigin", "expert");
    op.output("y").shape({dim("x", 0), dim("x", 1) / 2}).dtype(DType::FP8_E4M3).poolHint(MemoryPool::Recyclable);
    // One E8M0 byte covers 32 output activations; the trailing dimension
    // stores adjacent scale pairs, so its preceding dimension is D / 64.
    op.output("yScale").shape({dim("x", 0), dim("x", 1) / 2 / 32 / 2, cst(dim2)}).dtype(DType::FP8_E8M0).poolHint(MemoryPool::Recyclable);
    op.output("yOrigin").like(op.input("x")).shape({dim("x", 0), dim("x", 1) / 2}).dtype(DType::BF16).poolHint(MemoryPool::Recyclable);
    op.output("expert").like(op.input("groupList")).shape({dim("groupList", 0)});

    // Expert-based tiling: each expert is one tile.
    // Computation outputs tile by "em" (expert+M combined) and column dims.
    // Reads all of x and groupList (conservative data dependency).
    op.outputTile("y")
        .tileDims("em", "n")
        //.reads("x", {axismap::all(), axismap::all()})
        .reads("groupList", {axismap::all()});
    op.outputTile("yScale")
        .tileDims("em", "k", "e2")
        //.reads("x", {axismap::all(), axismap::all()})
        .reads("groupList", {axismap::all()});
    op.outputTile("yOrigin")
        .tileDims("em", "n")
        //.reads("x", {axismap::all(), axismap::all()})
        .reads("groupList", {axismap::all()});
    // Expert output: per-expert tile, reads corresponding expert from expert_depend.
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> SwigluGroupQuantTilingFunc(
    const OpTilingContext &ctx,
    SwigluGroupQuantOpArgs &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    int64_t row = static_cast<int64_t>(inputShape[0]);
    int64_t col = static_cast<int64_t>(inputShape[1]);

    // Get number of experts from groupList (ctx.inputs[1])
    int64_t numGroups = static_cast<int64_t>(ctx.inputs[1].shape[0]);
    int64_t expertTileCount = ctx.attrs.get<int64_t>("expert_tile_count", 32);
    if (numGroups <= 0 || expertTileCount <= 0) {
        throw std::invalid_argument("numGroups and expert_tile_count must be positive");
    }
    expertTileCount = std::min(expertTileCount, numGroups);

    int64_t hasWeight = ctx.attrs.get<int64_t>("hasWeight", 0);
    int64_t ubSize = ctx.attrs.get<int64_t>("ubSize", 253952);
    int64_t quantMode = ctx.attrs.get<int64_t>("quantMode", 1);
    int64_t coreNum = std::min(row, static_cast<int64_t>(56));
    float clampLimit = static_cast<float>(ctx.attrs.get<double>("clampLimit", 0.0));

    // Expert-based tiling: pass numGroups to DoOpTiling
    tilingData = DoOpTiling(row, col, hasWeight, clampLimit, ubSize, quantMode, coreNum, numGroups);
    tilingData.expertTileCount = expertTileCount;

    // Build expert-based tiles: numGroups tiles for each computation output + 1 per expert for expert output
    int64_t dim2 = 2;
    int64_t k = col / 2 / 32 / 2;
    int64_t e = dim2;
    std::vector<int64_t> expertSplits(
        static_cast<size_t>(expertTileCount), numGroups / expertTileCount);
    for (int64_t i = 0; i < numGroups % expertTileCount; ++i) ++expertSplits[i];

    // std::cout << "SwigluGroupQuant expert-based tiling: numGroups=" << numGroups
    //          << " expertTileCount=" << expertTileCount
    //          << " row=" << row << " col=" << col
    //          << " splitD=" << tilingData.splitD
    //          << " rowFactor=" << tilingData.rowFactor
    //          << " dFactor=" << tilingData.dFactor << std::endl;

    // Use repeatedTile: numGroups identical tiles, each covering the full row x col space.
    return {
        blade::repeatedTile("y", {row, tilingData.splitD}, expertTileCount),
        blade::repeatedTile("yScale", {row, k, e}, expertTileCount),
        blade::repeatedTile("yOrigin", {row, tilingData.splitD}, expertTileCount),
        blade::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(swiglu_group_quant,
    mk::operators::SwigluGroupQuantOpArgs,
    mk::operators::defineSwigluGroupQuantSchema,
    mk::operators::SwigluGroupQuantTilingFunc,
    {
        "swiglu_group_quant", "swiglu_group_quant", "./operators/swiglu_group_quant/kernel/swiglu_group_quant.cpp", blade::TileOpTypeVector,
    }
);
