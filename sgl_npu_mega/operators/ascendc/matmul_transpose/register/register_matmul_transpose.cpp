#include "register_matmul_transpose.h"

#include "blade.h"
#include "../../common/tile_metric.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMatmulTransposeSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_transpose").inputs("A", "B").outputs("Y");
    op.output("Y")
         .like(op.input("A"))
         .shape({dim("A", 0), dim("A", 1), dim("B", 2)});
    // Use coarse() for up_gate: init_routing output is 2D flat, so exact tile
    // dependency tracking via axismap is not applicable. Framework falls back to
    // conservative dependencies (consumer op depends on all producer tiles).
    op.outputTile("Y")
        .tileDims("e", "m", "h")
        .reads("A", {axismap::all(), axismap::all(), axismap::all()})
        .reads("B", {axismap::all(), axismap::all(), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> MatmulTransposeTilingFunc(
    const OpTilingContext &ctx,
    MatmulTransposeOpArgs &opArgs) {
    // X (inputs[0]) can be  3D [M, B, K] .

        // 2D X: [totalRows, K] �� M is total rows, K from W
    opArgs.M = ctx.inputs[0].shape[0];
    opArgs.K = static_cast<uint64_t>(ctx.inputs[0].shape[2]);
    opArgs.N = static_cast<uint64_t>(ctx.inputs[1].shape[2]);
    opArgs.numBatchs = static_cast<uint64_t>(ctx.inputs[1].shape[0]);

    constexpr uint64_t maxCoreNum = static_cast<uint64_t>(CORE_NUM);
    constexpr uint64_t tileM = 128;
    constexpr uint64_t tileN = 256;
    uint64_t totalTiles = opArgs.numBatchs * ((opArgs.M + tileM - 1) / tileM) *
                          ((opArgs.N + tileN - 1) / tileN);
    uint64_t coreNum = totalTiles < maxCoreNum ? totalTiles : maxCoreNum;

    return {blade::repeatedTile("Y", {static_cast<int64_t>(opArgs.M),
                                   static_cast<int64_t>(opArgs.numBatchs),
                                   static_cast<int64_t>(opArgs.N)},
                             static_cast<int64_t>(coreNum))};
}

MK_DEFINE_OP(matmul_transpose,
    mk::operators::MatmulTransposeOpArgs,
    mk::operators::defineMatmulTransposeSchema,
    mk::operators::MatmulTransposeTilingFunc,
    {
        "tiled_matmul_transpose", "matmul_transpose", "./operators/matmul_transpose/kernel/matmul_transpose.cpp", blade::TileOpTypeCube,
    }
);

}