#include "register_rms_norm_dynamic_mxfp8.h"
#include "op_host/rms_norm_dynamic_mxfp8_tiling.h"

namespace mk::operators {

using namespace blade;
namespace {
constexpr int64_t MXFP8_BLOCK_SIZE = 32;
} // namespace
/**
 * X: format:ND, shape:(row, col), dtype:float32
 * Gamma: format:ND, shape:(col), dtype:bfloat16
 * Y: format:ND, shape:(row, col), dtype:FP8E4M3
 * YScale: format:ND, shape:(row, col / 32), dtype:FP8E8M0
 **/
blade::SchemaBuilder defineRmsNormDynamicMxfp8Schema() {
    using namespace blade;
    auto op = schemaBuilder("rms_norm_dynamic_mxfp8").inputs("X", "Gamma").outputs("Y", "YScale");
    op.output("Y").like(op.input("X")).shape({dim("X", 0), dim("X", 1)}).dtype(DType::FP8_E4M3);
    op.output("YScale").like(op.input("X")).shape({dim("X", 0), (dim("X", 1) + MXFP8_BLOCK_SIZE - 1) / MXFP8_BLOCK_SIZE}).dtype(DType::FP8_E8M0);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> RmsNormDynamicMxfp8TilingFunc(
    const OpTilingContext &ctx,
    rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &tilingData) {
    tilingData.row = ctx.inputs[0].shape[0];
    tilingData.col = ctx.inputs[0].shape[1];
    tilingData.rowTile = 1;
    tilingData.colTile = tilingData.col;
    tilingData.epsilon = static_cast<float>(ctx.attrs.get<double>("epsilon", 1e-5f));
    tilingData.reciprocal = 1.0f / tilingData.col;
    return {
        TileSize{"Y", std::vector<int64_t>{static_cast<int64_t>(tilingData.rowTile), static_cast<int64_t>(tilingData.colTile)}},
        TileSize{"YScale", std::vector<int64_t>{static_cast<int64_t>(tilingData.rowTile), static_cast<int64_t>((tilingData.colTile + MXFP8_BLOCK_SIZE - 1) / MXFP8_BLOCK_SIZE)}}};
}
} // namespace mk::operators

MK_DEFINE_OP(rms_norm_dynamic_mxfp8,
    rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData,
    mk::operators::defineRmsNormDynamicMxfp8Schema,
    mk::operators::RmsNormDynamicMxfp8TilingFunc,
    {
        "rms_norm_dynamic_mxfp8",
        "rms_norm_dynamic_mxfp8",
        "./operators/rms_norm_dynamic_mxfp8/kernel/rms_norm_dynamic_mxfp8.cpp",
        blade::TileOpTypeVector,
    });