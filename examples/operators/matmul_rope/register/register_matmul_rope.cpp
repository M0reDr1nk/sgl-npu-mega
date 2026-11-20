#include "register_matmul_rope.h"
#include "op_host/matmul_rope_tiling.h"
#include "../../common/tile_metric.h"

namespace mk::operators {
/**
 * X: format:ND, shape:(B * S, numHead * (qcHeadSize + qrHeadSize)), dtype:float32
 * W: format:ND, shape:(numHead, qcHeadSize, qnHeadSize), dtype:bfloat16
 * Sin: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * Cos: format:ND, shape:(B * S, qrHeadSize), dtype:bfloat16
 * WorkSpace: format:ND, shape:(B * S, numHead * qcHeadSize), dtype:bfloat16
 * Y: format:ND, shape:(B * S, numHead, qnHeadSize + qrHeadSize), dtype:bfloat16
 **/
mk::SchemaBuilder defineMatmulRopeSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_rope").inputs("X", "W", "Sin", "Cos").outputs("Y");
    op.workspace("WorkSpace").like(op.input("W")).shape({dim("X", 0), dim("W", 0) * dim("W", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("Y").like(op.input("X")).shape({dim("X", 0), dim("W", 0), dim("W", 2) + dim("Sin", 1)}).dtype(DType::BF16);
    op.outputTile("Y")
        .tileDims("b", "n", "d")
        .reads("X", {axismap::dim("b"), axismap::all()})
        .reads("W", {axismap::dim("n"), axismap::all(), axismap::all()})
        .reads("Sin", {axismap::dim("b"), axismap::all()})
        .reads("Cos", {axismap::dim("b"), axismap::all()});
    return op;
}

std::vector<mk::TileSize> MatmulRopeTilingFunc(
    const OpTilingContext &ctx,
    matmulRope::MatmulRopeTilingData &tilingData) {
    tilingData.bs = ctx.inputs[0].shape[0];
    tilingData.numHead = ctx.inputs[1].shape[0];
    tilingData.matmulN = ctx.inputs[1].shape[2];
    tilingData.matmulK = ctx.inputs[1].shape[1];
    tilingData.ropeK = ctx.inputs[2].shape[1];
    auto tileInfo = tile2DMesh(tilingData.bs, tilingData.numHead, CORE_NUM);
    tilingData.tBs = tilingData.bs / tileInfo.first;
    tilingData.tNumHead = tilingData.numHead / tileInfo.second;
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
        "./operators/matmul_rope/kernel/matmul_rope.cpp",
        mk::TileOpTypeMix,
    });