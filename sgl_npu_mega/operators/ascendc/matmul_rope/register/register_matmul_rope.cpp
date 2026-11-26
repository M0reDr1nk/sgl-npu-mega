#include "register_matmul_rope.h"
#include "op_host/matmul_rope_tiling.h"
#include "op_host/matmul_rope_tile_grid.h"
namespace mk::operators {

using namespace blade;
/**
 * X: format:ND, shape:(B * S, numHead * (qcHeadSize + qrHeadSize)), dtype:float32
 * W: format:ND, shape:(numHead, qcHeadSize, qnHeadSize), dtype:bfloat16
 * Sin: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * Cos: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * WorkSpace: format:ND, shape:(B * S, numHead, qcHeadSize), dtype:bfloat16
 * Y: format:ND, shape:(B * S, numHead, qnHeadSize + qrHeadSize), dtype:bfloat16
 **/
blade::SchemaBuilder defineMatmulRopeSchema() {
    using namespace blade;
    // workSpace is a real input tensor produced by matmul_rope_cast; the tile
    // graph orders cast -> matmul through it (no in-kernel cross-core sync).
    // Rank-3 layout [B*S, numHead, matmulK] keeps tileDim "n" in head units on
    // both sides so the consumer can follow the cast tile's head segment
    // instead of axismap::all() over every head column.
    auto op = schemaBuilder("matmul_rope").inputs("X", "W", "Sin", "Cos", "workSpace").outputs("Y");
    op.output("Y").like(op.input("X")).shape({dim("X", 0), dim("W", 0), dim("W", 2) + dim("Sin", 1)}).dtype(DType::BF16);
    op.outputTile("Y")
        .tileDims("b", "n", "d")
        .reads("X", {axismap::dim("b"), axismap::all()})
        .reads("W", {axismap::dim("n"), axismap::all(), axismap::all()})
        .reads("Sin", {axismap::dim("b"), axismap::all()})
        .reads("Cos", {axismap::dim("b"), axismap::all()})
        .reads("workSpace", {axismap::dim("b"), axismap::dim("n"), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> MatmulRopeTilingFunc(
    const OpTilingContext &ctx,
    matmulRope::MatmulRopeTilingData &tilingData) {
    tilingData.bs = ctx.inputs[0].shape[0];
    tilingData.numHead = ctx.inputs[1].shape[0];
    tilingData.matmulN = ctx.inputs[1].shape[2];
    tilingData.matmulK = ctx.inputs[1].shape[1];
    tilingData.ropeK = ctx.inputs[2].shape[1];
    FillMatmulRopeTileGrid(tilingData);
    tilingData.tMatmulN = tilingData.matmulN;
    return {
        TileSize{"Y", std::vector<int64_t>{tilingData.tBs, tilingData.tNumHead, tilingData.matmulN + tilingData.ropeK}},
       };
}
} // namespace mk::operators

MK_DEFINE_OP(matmul_rope,
    matmulRope::MatmulRopeTilingData,
    mk::operators::defineMatmulRopeSchema,
    mk::operators::MatmulRopeTilingFunc,
    {
        "matmul_rope",
        "matmul_rope",
        "./operators/matmul_rope/register/op_kernel/matmul_rope.cpp",
        blade::TileOpTypeMix,
    });
