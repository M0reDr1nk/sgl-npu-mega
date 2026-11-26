#include "register_concat_D.h"
#include "op_host/concat_D_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineConcat2dSchema() {
    using namespace blade;
    auto op = schemaBuilder("concat_D_2d").inputs("x1", "x2").outputs("y");
    op.output("y").like(op.input("x1")).poolHint(MemoryPool::Recyclable);
    op.output("y").shape({dim("x1", 0), dim("x1", 1) + dim("x2", 1)});
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()});
    op.inlineSync();
    return op;
}

blade::SchemaBuilder defineConcat3dSchema() {
    using namespace blade;
    auto op = schemaBuilder("concat_D_3d").inputs("x1", "x2").outputs("y");
    op.output("y").like(op.input("x1")).poolHint(MemoryPool::Recyclable);
    op.output("y").shape({dim("x1", 0), dim("x1", 1), dim("x1", 2) + dim("x2", 2)});
    op.outputTile("y")
        .tileDims("b", "m", "n")
        .reads("x1", {axismap::dim("b"), axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("b"), axismap::dim("m"), axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> Concat2dTilingFunc(
    const OpTilingContext &ctx, ConcatOpTilingData &tilingData) {

    const auto &x1Shape = ctx.inputs[0].shape;
    const auto &x2Shape = ctx.inputs[1].shape;

    uint32_t totalRows = 1;
    for (size_t i = 0; i < x1Shape.size() - 1; i++)
        totalRows *= static_cast<uint32_t>(x1Shape[i]);

    uint32_t x1Col = static_cast<uint32_t>(x1Shape.back());
    uint32_t x2Col = static_cast<uint32_t>(x2Shape.back());
    uint32_t yCol = x1Col + x2Col;

    uint32_t numCore = (totalRows < 24) ? totalRows : 24;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    tilingData.totalRows = totalRows;
    tilingData.x1Col = x1Col;
    tilingData.x2Col = x2Col;
    tilingData.yCol = yCol;
    tilingData.blockRows = blockRows;

    return {TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(blockRows), static_cast<int64_t>(yCol)}}};
}

std::vector<blade::TileSize> Concat3dTilingFunc(
    const OpTilingContext &ctx, ConcatOpTilingData &tilingData) {

    const auto &x1Shape = ctx.inputs[0].shape;
    const auto &x2Shape = ctx.inputs[1].shape;

    uint32_t totalRows = 1;
    for (size_t i = 0; i < x1Shape.size() - 1; i++)
        totalRows *= static_cast<uint32_t>(x1Shape[i]);

    uint32_t x1Col = static_cast<uint32_t>(x1Shape.back());
    uint32_t x2Col = static_cast<uint32_t>(x2Shape.back());
    uint32_t yCol = x1Col + x2Col;

    uint32_t numCore = (totalRows < 24) ? totalRows : 24;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    tilingData.totalRows = totalRows;
    tilingData.x1Col = x1Col;
    tilingData.x2Col = x2Col;
    tilingData.yCol = yCol;
    tilingData.blockRows = blockRows;

    return {TileSize{"y", std::vector<int64_t>{1, static_cast<int64_t>(blockRows), static_cast<int64_t>(yCol)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(concat_D_2d, ConcatOpTilingData,
    mk::operators::defineConcat2dSchema, mk::operators::Concat2dTilingFunc,
    {"concat_D", "concat_D", "./operators/concat_D/op_kernel/concat_D.cpp", blade::TileOpTypeVector});

MK_DEFINE_OP(concat_D_3d, ConcatOpTilingData,
    mk::operators::defineConcat3dSchema, mk::operators::Concat3dTilingFunc,
    {"concat_D", "concat_D", "./operators/concat_D/op_kernel/concat_D.cpp", blade::TileOpTypeVector});