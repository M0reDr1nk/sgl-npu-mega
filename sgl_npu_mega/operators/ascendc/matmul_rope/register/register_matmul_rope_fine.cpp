#include "register_matmul_rope.h"
#include "op_host/matmul_rope_tiling.h"
#include "op_host/matmul_rope_tile_grid.h"

namespace mk::operators {

using namespace blade;

/**
 * X: format:ND, shape:(B * S, numHead * (qcHeadSize + qrHeadSize)), dtype:bfloat16
 * W: format:ND, shape:(numHead, qcHeadSize, qnHeadSize), dtype:bfloat16
 * Sin: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * Cos: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * Y: format:ND, shape:(B * S, numHead, qnHeadSize + qrHeadSize), dtype:bfloat16
 *
 * Fine-grained single-op path (MK_MATMUL_ROPE_CAST_IN_PREV=1): q_b_proj
 * already published BF16 (fixpipe F322BF16), so there is no cast half and no
 * workSpace tensor. Cube and rope write disjoint Y columns in one MIX tile.
 **/
blade::SchemaBuilder defineMatmulRopeFineSchema() {
    using namespace blade;
    auto op = schemaBuilder("matmul_rope_fine").inputs("X", "W", "Sin", "Cos").outputs("Y");
    op.output("Y").like(op.input("X")).shape({dim("X", 0), dim("W", 0), dim("W", 2) + dim("Sin", 1)}).dtype(DType::BF16);
    op.outputTile("Y")
        .tileDims("b", "n", "d")
        .reads("X", {axismap::dim("b"), axismap::all()})
        .reads("W", {axismap::dim("n"), axismap::all(), axismap::all()})
        .reads("Sin", {axismap::dim("b"), axismap::all()})
        .reads("Cos", {axismap::dim("b"), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> MatmulRopeFineTilingFunc(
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

}  // namespace mk::operators

MK_DEFINE_OP(matmul_rope_fine,
    matmulRope::MatmulRopeTilingData,
    mk::operators::defineMatmulRopeFineSchema,
    mk::operators::MatmulRopeFineTilingFunc,
    {
        "matmul_rope_fine",
        "matmul_rope_fine",
        "./operators/matmul_rope/register/op_kernel/matmul_rope_fine.cpp",
        blade::TileOpTypeMix,
    });
