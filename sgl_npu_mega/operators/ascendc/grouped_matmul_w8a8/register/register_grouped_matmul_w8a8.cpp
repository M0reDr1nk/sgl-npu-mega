#include "register_grouped_matmul_w8a8.h"
#include "blade.h"

#include <stdexcept>

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineGroupedMatmulW8A8Schema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_w8a8")
        .inputs("X", "W", "groupList", "scaleA", "scaleB")
        .outputs("Y");
    op.output("Y")
         .like(op.input("X"))
        .dtype(DType::BF16)
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.outputTile("Y")
        .tileDims("em", "h")
        .reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> GroupedMatmulW8A8TilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {

    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];

    opArgs.M = static_cast<uint64_t>(totalM);  // 
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);

    return {blade::repeatedTile("Y", {totalM, static_cast<int64_t>(opArgs.N)}, numGroups)};
}

MK_DEFINE_OP(tiled_grouped_matmul_w8a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulW8A8Schema,
    mk::operators::GroupedMatmulW8A8TilingFunc,
    {
        "tiled_grouped_matmul_w8a8",  
        "grouped_matmul_w8a8",         
        "./operators/grouped_matmul_w8a8/kernel/grouped_matmul_w8a8.cpp",  
        blade::TileOpTypeCube,         
    }
);

} // namespace mk::operators

namespace mk::operators {
using namespace blade;
blade::SchemaBuilder defineGroupedMatmulW8A8NdSchema()
{
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_w8a8_nd")
        .inputs("X", "W", "groupList", "scaleA", "scaleB", "activeExperts")
        .outputs("Y");
    op.output("Y")
        .like(op.input("X"))
        .dtype(DType::BF16)
        .shape({dim("X", 0), dim("W", 1)});
    op.outputTile("Y")
        .tileDims("em", "h")
        .reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all()})
        .reads("groupList", {axismap::all()})
        .reads("scaleA", {axismap::all(), axismap::all(), axismap::all()})
        .reads("scaleB", {axismap::all(), axismap::all(), axismap::all()})
        .reads("activeExperts", {axismap::all()});
    return op;
}

std::vector<blade::TileSize> GroupedMatmulW8A8NdTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulOpArgs &opArgs)
{
    const auto &weightShape = ctx.inputs[1].shape;
    opArgs.M = static_cast<uint64_t>(ctx.inputs[0].shape[0]);
    opArgs.N = static_cast<uint64_t>(weightShape[1]);
    opArgs.K = static_cast<uint64_t>(weightShape[2]);
    opArgs.numGroups = static_cast<uint64_t>(weightShape[0]);
    if (ctx.inputs[5].shape != std::vector<int64_t>{weightShape[0] + 1} ||
        ctx.inputs[5].dtype != DType::I32) {
        throw std::invalid_argument("W8A8 requires an int32 active-expert count followed by expert IDs");
    }
    // The lanes partition active experts and N blocks on A5 at execution time.
    constexpr int64_t cubeLanes = 32;
    return {blade::repeatedTile("Y", {ctx.inputs[0].shape[0], weightShape[1]}, cubeLanes)};
}
} // namespace mk::operators

MK_DEFINE_OP(tiled_grouped_matmul_w8a8_nd,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulW8A8NdSchema,
    mk::operators::GroupedMatmulW8A8NdTilingFunc,
    {
        "tiled_grouped_matmul_w8a8_nd",
        "grouped_matmul_w8a8",
        "./operators/grouped_matmul_w8a8/kernel/grouped_matmul_w8a8.cpp",
        blade::TileOpTypeCube,
    }
);
