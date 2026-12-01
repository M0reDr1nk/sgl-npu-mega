#include "register_grouped_matmul_w4a8.h"

#include "blade.h"
#include "common/get_core_num.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

SwigluGroupQuantTilingData DoOpTiling(
    int64_t row, int64_t col, int64_t hasWeight, float clampLimit,
    int64_t ubSize, int64_t quantMode, int64_t coreNum, int64_t numGroups);

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_gateup_w4a8").inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend").outputs("Y", "expert");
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
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineGroupedMatmulDownSchemaImpl(const char *name, bool splitN) {
    using namespace blade;
    auto op = schemaBuilder(name).inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend").outputs("Y", "expert");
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
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    if (splitN) {
        // N-split lanes do not correspond to upstream expert lanes. Every
        // lane can consume rows from any upstream tile at runtime.
        op.outputTile("Y")
            .reads("X", {axismap::all(), axismap::all()})
            .reads("scaleA", {axismap::all(), axismap::all(), axismap::all()})
            .reads("groupList", {axismap::all()});
        op.outputTile("expert").tileDims("e")
            .reads("expert_depend", {axismap::all()});
    } else {
        op.outputTile("expert").tileDims("e")
            .reads("expert_depend", {axismap::dim("e")});
    }
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineGroupedMatmulDownSchema() {
    return defineGroupedMatmulDownSchemaImpl("tiled_grouped_matmul_down_w4a8", false);
}

blade::SchemaBuilder defineGroupedMatmulDownNSplitSchema() {
    return defineGroupedMatmulDownSchemaImpl("tiled_grouped_matmul_down_nsplit_w4a8", true);
}

blade::SchemaBuilder defineGroupedMatmulGateUpSwigluSchemaImpl(const char *name, bool ubFusion) {
    using namespace blade;
    constexpr int64_t scalePair = 2;
    auto op = schemaBuilder(name)
        .inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend")
        .outputs("gateUp", "Y", "YScale", "YOrigin", "expert");
    op.output("gateUp")
        .like(op.input("X"))
        .dtype(DType::BF16)
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3)})
        .poolHint(MemoryPool::Recyclable);
    op.output("Y")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2})
        .dtype(DType::FP8_E4M3)
        .poolHint(MemoryPool::Recyclable);
    op.output("YScale")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2 / 32 / 2, cst(scalePair)})
        .dtype(DType::FP8_E8M0)
        .poolHint(MemoryPool::Recyclable);
    op.output("YOrigin")
        .shape({dim("X", 0), dim("W", 2) * dim("W", 3) / 2})
        .dtype(DType::BF16)
        .poolHint(MemoryPool::Recyclable);
    op.output("expert").like(op.input("groupList")).shape({dim("groupList", 0)});

    if (ubFusion) {
        op.coarse();
        op.inlineSync();
        return op;
    }

    op.outputTile("gateUp")
        .tileDims("em", "h")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("Y")
        .tileDims("em", "n")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("YScale")
        .tileDims("em", "k", "e2")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("YOrigin")
        .tileDims("em", "n")
        .reads("groupList", {axismap::all()})
        .reads("active_experts", {axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all(), axismap::all(), axismap::all()});
    op.outputTile("expert")
        .tileDims("e")
        .reads("expert_depend", {axismap::dim("e")});
    op.skipPreDispatch();
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineGroupedMatmulGateUpSwigluSchema() {
    return defineGroupedMatmulGateUpSwigluSchemaImpl("tiled_grouped_matmul_gateup_swiglu_w4a8", false);
}

blade::SchemaBuilder defineGroupedMatmulGateUpSwigluUbSchema() {
    return defineGroupedMatmulGateUpSwigluSchemaImpl("tiled_grouped_matmul_gateup_swiglu_ub_w4a8", true);
}

blade::SchemaBuilder defineGroupedMatmulFinalizeUbSchema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_finalize_ub_w4a8")
        .inputs("X", "W", "groupList", "scaleA", "scaleB", "active_experts", "expert_depend",
                "rowMap", "expertIds", "routingWeights", "skip")
        .outputs("down", "Y");
    op.output("down").shape({dim("X", 0), dim("W", 2) * dim("W", 3)})
        .dtype(DType::BF16).poolHint(MemoryPool::Recyclable);
    op.output("Y").shape({dim("routingWeights", 0), dim("W", 2) * dim("W", 3)})
        .dtype(DType::BF16).poolHint(MemoryPool::Recyclable);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> GroupedMatmulUbTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulFusedArgs &args) {
    const bool gateUp = ctx.inputs.size() == 7;
    args = {};
    args.m = ctx.inputs[0].shape[0];
    args.n = ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3];
    args.k = ctx.inputs[0].shape[1];
    args.numExperts = ctx.inputs[1].shape[0];
    if (!args.m || !args.n || !args.k || !args.numExperts || args.k % 64 ||
        (gateUp ? args.n % 128 : args.n % 16)) {
        throw std::invalid_argument("W4A8 UB fusion requires positive shapes, K aligned to 64, gate/up N aligned to 128 or down N aligned to 16");
    }
    if (args.k != static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4])) {
        throw std::invalid_argument("W4A8 UB fusion activation/weight K mismatch");
    }
    args.dumpIntermediates = ctx.attrs.get<int64_t>("dump_intermediates", 0) != 0;
    args.routedScale = static_cast<float>(ctx.attrs.get<double>("routed_scale", 1.0));
    args.pipelineDepth = ctx.attrs.get<int64_t>("pipeline_depth", 2);
    args.balanceGateTail = gateUp
        ? static_cast<uint32_t>(ctx.attrs.get<int64_t>("balance_gate_tail", 0))
        : 0;
    args.tileN = ctx.attrs.get<int64_t>("fused_tile_n", 256);
    if ((args.pipelineDepth != 1 && args.pipelineDepth != 2) ||
        (args.tileN != 128 && args.tileN != 256 && (gateUp || args.tileN != 512))) {
        throw std::invalid_argument("W4A8 UB fusion requires pipeline depth 1/2, gate N tile 128/256, down N tile 128/256/512");
    }
    if (ctx.attrs.items.count("fused_tile_count")) {
        const auto lanes = ctx.attrs.get<int64_t>("fused_tile_count", 32);
        if (lanes < 1 || lanes > 32) {
            throw std::invalid_argument("W4A8 UB fusion requires 1..32 explicit lanes");
        }
        args.lanes = static_cast<uint32_t>(lanes);
    } else {
        args.lanes = get_core_num(CoreType::AICORE);
    }
    if (gateUp) {
        const int64_t m = args.m, n = args.n, lanes = args.lanes, experts = args.numExperts;
        return {blade::repeatedTile("gateUp", {m, n}, lanes),
                blade::repeatedTile("Y", {m, n / 2}, lanes),
                blade::repeatedTile("YScale", {m, n / 128, 2}, lanes),
                blade::repeatedTile("YOrigin", {m, n / 2}, lanes),
                blade::repeatedTile("expert", {experts}, lanes)};
    }
    args.topk = ctx.inputs[9].shape[1];
    args.hasSkip = ctx.inputs[10].shape[0] != 0;
    const int64_t tokens = ctx.inputs[9].shape[0];
    if (!args.topk || args.topk > 16 || args.m != tokens * args.topk ||
        ctx.inputs[7].shape != std::vector<int64_t>{static_cast<int64_t>(args.m)} ||
        ctx.inputs[8].shape != ctx.inputs[9].shape ||
        ctx.inputs[7].dtype != DType::I32 || ctx.inputs[8].dtype != DType::I32 ||
        ctx.inputs[9].dtype != DType::F32 || ctx.inputs[10].dtype != DType::BF16 ||
        (args.hasSkip && ctx.inputs[10].shape != std::vector<int64_t>{tokens, static_cast<int64_t>(args.n)})) {
        throw std::invalid_argument("W4A8 fused finalize requires int32 routing indices, FP32 weights, topk 1..16 and an optional BF16 skip matching output");
    }
    return {blade::repeatedTile("down", {static_cast<int64_t>(args.m), static_cast<int64_t>(args.n)}, args.lanes),
            blade::repeatedTile("Y", {tokens, static_cast<int64_t>(args.n)}, args.lanes)};
}

std::vector<blade::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    
    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];
    // One logical tile per possible AICore lane. At runtime active experts
    // are striped over these lanes instead of assigning a fixed expert count.
    int64_t expertTileCount = ctx.attrs.get<int64_t>("expert_tile_count", 32);
    if (numGroups <= 0 || expertTileCount <= 0) {
        throw std::invalid_argument("numGroups and expert_tile_count must be positive");
    }
    expertTileCount = std::min(expertTileCount, numGroups);

    opArgs.M = static_cast<uint64_t>(totalM); 
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.expertTileCount = static_cast<uint64_t>(expertTileCount);
    std::vector<int64_t> expertSplits(
        static_cast<size_t>(expertTileCount), numGroups / expertTileCount);
    for (int64_t i = 0; i < numGroups % expertTileCount; ++i) ++expertSplits[i];

    return {blade::repeatedTile("Y", {totalM, static_cast<int64_t>(opArgs.N)}, expertTileCount),
        blade::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}}
    };
}

std::vector<blade::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulSwigluOpArgs &opArgs) {
    static_assert(
        offsetof(GroupedMatmulSwigluOpArgs, swiglu) == sizeof(GroupedMatmulOpArgs),
        "fused kernel tiling ABI must keep matmul fields first");

    int64_t totalM = ctx.inputs[0].shape[0];
    int64_t numGroups = ctx.inputs[1].shape[0];
    int64_t expertTileCount = ctx.attrs.get<int64_t>("expert_tile_count", 32);
    if (numGroups <= 0 || expertTileCount <= 0) {
        throw std::invalid_argument("numGroups and expert_tile_count must be positive");
    }
    expertTileCount = std::min(expertTileCount, numGroups);

    opArgs.matmul.M = static_cast<uint64_t>(totalM);
    opArgs.matmul.K = static_cast<uint64_t>(ctx.inputs[1].shape[1] * ctx.inputs[1].shape[4]);
    opArgs.matmul.N = static_cast<uint64_t>(ctx.inputs[1].shape[2] * ctx.inputs[1].shape[3]);
    opArgs.matmul.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.matmul.expertTileCount = static_cast<uint64_t>(expertTileCount);

    constexpr int64_t ubSize = 253952;
    constexpr int64_t mxQuantMode = 1;
    opArgs.swiglu = DoOpTiling(
        totalM, static_cast<int64_t>(opArgs.matmul.N), 0, 0.0f,
        ubSize, mxQuantMode, expertTileCount, numGroups);
    opArgs.swiglu.expertTileCount = expertTileCount;

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(expertTileCount), numGroups / expertTileCount);
    for (int64_t i = 0; i < numGroups % expertTileCount; ++i) ++expertSplits[i];

    const int64_t gateUpN = static_cast<int64_t>(opArgs.matmul.N);
    const int64_t outputN = gateUpN / 2;
    return {
        blade::repeatedTile("gateUp", {totalM, gateUpN}, expertTileCount),
        blade::repeatedTile("Y", {totalM, outputN}, expertTileCount),
        blade::repeatedTile("YScale", {totalM, outputN / 64, 2}, expertTileCount),
        blade::repeatedTile("YOrigin", {totalM, outputN}, expertTileCount),
        blade::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}}
    };
}

MK_DEFINE_OP(tiled_grouped_matmul_gateup_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down_nsplit_w4a8,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownNSplitSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_w4a8_down", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_gateup_swiglu_w4a8,
    mk::operators::GroupedMatmulSwigluOpArgs,
    mk::operators::defineGroupedMatmulGateUpSwigluSchema,
    mk::operators::GroupedMatmulGateUpSwigluTilingFunc,
    {
        "tiled_grouped_matmul_w4a8_swiglu", "grouped_matmul_w4a8", "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_gateup_swiglu_ub_w4a8,
    GroupedMatmulFusedArgs,
    mk::operators::defineGroupedMatmulGateUpSwigluUbSchema,
    mk::operators::GroupedMatmulUbTilingFunc,
    {"tiled_grouped_matmul_w4a8_swiglu_ub", "grouped_matmul_w4a8",
     "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix}
);

MK_DEFINE_OP(tiled_grouped_matmul_finalize_ub_w4a8,
    GroupedMatmulFusedArgs,
    mk::operators::defineGroupedMatmulFinalizeUbSchema,
    mk::operators::GroupedMatmulUbTilingFunc,
    {"tiled_grouped_matmul_w4a8_finalize_ub", "grouped_matmul_w4a8",
     "./operators/grouped_matmul_w4a8/kernel/grouped_matmul_w4a8.cpp", blade::TileOpTypeMix}
);
}
