#include "register_grouped_matmul_w8a8.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulW8A8Schema() {
    using namespace mk;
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

std::vector<mk::TileSize> GroupedMatmulW8A8TilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {

    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];

    opArgs.M = static_cast<uint64_t>(totalM);  // 
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);

    return {mk::repeatedTile("Y", {totalM, static_cast<int64_t>(opArgs.N)}, numGroups)};
}

MK_DEFINE_OP(tiled_grouped_matmul_w8a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulW8A8Schema,
    mk::operators::GroupedMatmulW8A8TilingFunc,
    {
        "tiled_grouped_matmul_w8a8",  
        "grouped_matmul_w8a8",         
        "./operators/grouped_matmul_w8a8/kernel/grouped_matmul_w8a8.cpp",  
        mk::TileOpTypeCube,         
    }
);

}