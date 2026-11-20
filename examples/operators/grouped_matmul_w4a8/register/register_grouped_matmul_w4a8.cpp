#include "register_grouped_matmul_w4a8.h"

#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_gateup_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB", "expert_depend").outputs("Y", "expert");
    op.output("Y")
         .like(op.input("X"))
         .dtype(DType::BF16)
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.output("expert")
         .like(op.input("groupList"))
         .shape({dim("groupList", 0)});
    op.outputTile("Y")
        .tileDims("em", "h")
        .reads("groupList", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.skipPreDispatch();
    return op;
}

mk::SchemaBuilder defineGroupedMatmulDownSchema() {
    using namespace mk;
    auto op = schemaBuilder("tiled_grouped_matmul_down_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB", "expert_depend").outputs("Y", "expert");
    op.output("Y")
         .like(op.input("X"))
         .dtype(DType::BF16)
         .shape({dim("X", 0), dim("W", 2) * dim("W", 3)});
    op.output("expert")
         .like(op.input("groupList"))
         .shape({dim("groupList", 0)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("em", "h")
        //.reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    return op;
}

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    
    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];
    int64_t perM = totalM / numGroups;

    opArgs.M = static_cast<uint64_t>(totalM); 
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);

    return {mk::repeatedTile("Y", {totalM, static_cast<int64_t>(opArgs.N)}, numGroups),
        mk::TileSize{"expert", std::vector<int64_t>{1}}
    };
}

MK_DEFINE_OP(tiled_grouped_matmul_gateup_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", mk::TileOpTypeMix,
    }
);
}
