#include "register_grouped_matmul.h"

#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineGroupedMatmulUpGateSchema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_up_gate").inputs("X", "W", "groupList").outputs("Y");
    op.output("Y")
         .like(op.input("X"))
         .shape({dim("W", 0), dim("X", 0), dim("W", 1)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("X", {axismap::all(), axismap::all()})
        .reads("W", {axismap::all(), axismap::all(), axismap::all()});
    op.skipPreDispatch();
    return op;
}

blade::SchemaBuilder defineGroupedMatmulUpGateNSplitSchema() {
    using namespace blade;
    auto op = schemaBuilder("tiled_grouped_matmul_up_gate_nsplit").inputs("X", "W", "groupList").outputs("Y");
    // Output Y shape: [numExperts, M, N] �� same as up_gate, but tiles only split N.
    op.output("Y")
         .like(op.input("X"))
         .shape({dim("W", 0), dim("X", 0), dim("W", 1)});
    // N-only tiling: 3 tileDims matching output rank [numExperts, M, N],
    // but e and m are not split (each tile covers all experts, all M rows).
    // Only "h" (N dimension) is split into TN-sized slices.
    // tileDims count MUST equal output rank (enforced by op_builder).
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        // X is 2D flat [totalRows, K] �� cannot be statically partitioned by
        // expert.  Use dataDep() so the tile-graph builder falls back to
        // conservative read-region for X (all X per tile).
        .reads("X", {axismap::all(), axismap::all()})
        // W is 3D [numExperts, N, K] in NZ layout:
        //   dim0 (experts): axismap::all() �� each N-slice reads ALL experts' weight
        //   dim1 (N):       axismap::dim("h") �� only the N-slice columns
        //   dim2 (K):       axismap::all() �� full K dimension
        .reads("W", {axismap::all(), axismap::dim("h"), axismap::all()});
    return op;
}

blade::SchemaBuilder defineGroupedMatmulDownSchema() {
    using namespace blade;

    auto op = schemaBuilder("tiled_grouped_matmul_down").inputs("X", "W", "groupList").outputs("Y");
    op.output("Y")
        .like(op.input("X"))
        .shape({dim("X", 0), dim("X", 1), dim("W", 1)});
    // op.coarse();
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("X", {axismap::dim("e"), axismap::dim("m"), axismap::all()})
        // W is 3D [numExperts, N, K]: dim0=expert, dim1=N(tiled by h), dim2=K(all)
        .reads("W", {axismap::dim("e"), axismap::dim("h"), axismap::all()});
    return op;
}

std::vector<blade::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    // X (inputs[0]) can be 2D [M, K] (up_gate: flat tokens from init_routing)
    // or 3D [numExperts, M, K] (down: from swiglu output).
    // In both cases, the kernel reads/writes data in 2D flat layout indexed by groupList.
    // The 3D schema shape controls tile count and buffer allocation, not memory layout.
    const size_t xRank = ctx.inputs[0].shape.size();
    if (xRank == 2) {
        // 2D X: [totalRows, K] �� M is total rows, K from W
        opArgs.M = ctx.inputs[0].shape[0];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    } else {
        // 3D X: [numExperts, totalRows, K] �� M is total rows (dim1)
        opArgs.M = ctx.inputs[0].shape[1];
        opArgs.K = static_cast<uint64_t>(ctx.inputs[0].shape[2]);
    }
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    opArgs.numGroups = static_cast<uint64_t>(ctx.inputs[1].shape[0]);
    // ldn = full N for NZ layout stride calculation (like BLAS ldb).
    // This is the complete N dimension, separate from TN (tile size for splitting).
    opArgs.ldn = opArgs.N;

    // TN (N-dimension tile size) control for N-direction splitting.
    // Total MK tiles = numExperts �� ceil(N / TN).
    // Smaller TN �� more tiles along N; larger TN �� fewer tiles.
    //
    // Kernel L1 tile shapes (compile-time in grouped_matmul.cpp):
    //   up_gate: L1N = 384
    //   down:    L1N = 256
    //
    // Alignment: TN must be multiple of C0_NUM_PER_FRACTAL (16 for bf16) for NZ layout.
    uint64_t UP_GATE_L1N = opArgs.N;
    uint64_t DOWN_L1N = opArgs.N;
    uint64_t NZ_COL_ALIGN = 16;

    if (opArgs.M == 1) {
        DOWN_L1N  /= 2;
    }

    auto itTN = ctx.attrs.items.find("tile_n");
    if (itTN != ctx.attrs.items.end()) {
        uint64_t explicitTN = static_cast<uint64_t>(std::get<int64_t>(itTN->second));
        if (explicitTN > 0 && explicitTN <= opArgs.N) {
            opArgs.TN = ((explicitTN + NZ_COL_ALIGN - 1) / NZ_COL_ALIGN) * NZ_COL_ALIGN;
            if (opArgs.TN > opArgs.N) {
                opArgs.TN = opArgs.N;
            }
        } else {
            opArgs.TN = opArgs.N;
        }
    } else {
        if (xRank == 3) {
            opArgs.TN = (opArgs.N > DOWN_L1N) ? DOWN_L1N : opArgs.N;
        } else {
            opArgs.TN = (opArgs.N > UP_GATE_L1N) ? UP_GATE_L1N : opArgs.N;
        }
    }

    auto outputShape = ctx.outputs[0].shape;
    return {blade::TileSize{"Y", std::vector<int64_t>{1, outputShape[1], static_cast<int64_t>(opArgs.TN)}}};
}

std::vector<blade::TileSize> GroupedMatmulNSplitTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulOpArgs &opArgs) {
    // N-only split variant: X is always 2D [totalRows, K] (up_gate).
    // Each tile covers ALL experts but only one N-slice.
    // Tile count = ceil(N / TN) �� no expert splitting.
    opArgs.M = ctx.inputs[0].shape[0];
    opArgs.K = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    opArgs.numGroups = static_cast<uint64_t>(ctx.inputs[1].shape[0]);
    opArgs.ldn = opArgs.N;

    constexpr uint64_t UP_GATE_L1N = 32;
    constexpr uint64_t NZ_COL_ALIGN = 16;

    auto itTN = ctx.attrs.items.find("tile_n");
    if (itTN != ctx.attrs.items.end()) {
        uint64_t explicitTN = static_cast<uint64_t>(std::get<int64_t>(itTN->second));
        if (explicitTN > 0 && explicitTN <= opArgs.N) {
            opArgs.TN = ((explicitTN + NZ_COL_ALIGN - 1) / NZ_COL_ALIGN) * NZ_COL_ALIGN;
            if (opArgs.TN > opArgs.N) {
                opArgs.TN = opArgs.N;
            }
        } else {
            opArgs.TN = opArgs.N;
        }
    } else {
        opArgs.TN = (opArgs.N > UP_GATE_L1N) ? UP_GATE_L1N : opArgs.N;
    }

    auto outputShape = ctx.outputs[0].shape;
    // N-only split: e-dim tile = numExperts (full), m-dim tile = totalRows (full), h-dim tile = TN.
    // System computes tileNNum = N / TN tiles, e/m dims each produce 1 tile.
    return {blade::TileSize{"Y", std::vector<int64_t>{
        static_cast<int64_t>(opArgs.numGroups),
        outputShape[1],
        static_cast<int64_t>(opArgs.TN)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(tiled_grouped_matmul_up_gate,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_up_gate_mk", "grouped_matmul", "./operators/grouped_matmul/kernel/grouped_matmul.cpp", blade::TileOpTypeCube,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_up_gate_nsplit,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulUpGateNSplitSchema,
    mk::operators::GroupedMatmulNSplitTilingFunc,
    {
        "tiled_grouped_matmul_up_gate_nsplit_mk", "grouped_matmul", "./operators/grouped_matmul/kernel/grouped_matmul.cpp", blade::TileOpTypeCube,
    }
);

MK_DEFINE_OP(tiled_grouped_matmul_down,
    mk::operators::GroupedMatmulOpArgs,
    mk::operators::defineGroupedMatmulDownSchema,
    mk::operators::GroupedMatmulTilingFunc,
    {
        "tiled_grouped_matmul_down_mk", "grouped_matmul", "./operators/grouped_matmul/kernel/grouped_matmul.cpp", blade::TileOpTypeCube,
    }
);
