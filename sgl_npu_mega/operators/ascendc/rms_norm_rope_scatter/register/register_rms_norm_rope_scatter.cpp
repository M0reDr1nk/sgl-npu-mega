#include "register_rms_norm_rope_scatter.h"
#include "op_host/rms_norm_rope_scatter_tiling.h"

namespace mk::operators {

using namespace blade;
namespace {
constexpr int64_t MXFP8_BLOCK_SIZE = 32;
} // namespace
/**
 * X: format:ND, shape:(row, kvHeadSize + krHeadSize), dtype:float32
 * Gamma: format:ND, shape:(kvHeadSize), dtype:bfloat16
 * Sin: format:ND, shape:(row, krHeadSize), dtype:bfloat16
 * Cos: format:ND, shape:(row, krHeadSize), dtype:bfloat16
 * KvKrCache: format:BSND, shape:(blockNum, blockSize, 1, 656), dtype:FP8E4M3
 * CacheIndex: format:ND, shape:(row), dtype:int64
 * KvKrCacheUpdate: same as KvKrCache and contain a same dataPtr.
 **/
blade::SchemaBuilder defineRmsNormRopeScatterSchema() {
    using namespace blade;
    auto op = schemaBuilder("rms_norm_rope_scatter").inputs("X", "Gamma", "Sin", "Cos", "KvKrCache", "CacheIndex").outputs("KvKrCacheUpdate");
    op.output("KvKrCacheUpdate").like(op.input("KvKrCache")).shapeLike(op.input("KvKrCache")).dtype(DType::FP8_E4M3);
    op.coarse();
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> RmsNormRopeScatterTilingFunc(
    const OpTilingContext &ctx,
    rmsNormRope::RmsNormRopeSctterTilingData &tilingData) {
    tilingData.row = ctx.inputs[0].shape[0];
    tilingData.rmsNormHeadSize = ctx.inputs[1].shape[0];
    tilingData.ropeHeadSize = ctx.inputs[2].shape[1];
    tilingData.rowTile = 1;
    tilingData.epsilon =  static_cast<float>(ctx.attrs.get<double>("epsilon", 1e-5f));
    tilingData.reciprocal = 1.0f / tilingData.rmsNormHeadSize;
    const auto &kvkrCacheShape = ctx.inputs[4].shape;
    return {
        blade::repeatedTile("KvKrCacheUpdate", std::vector<int64_t>(kvkrCacheShape.begin(), kvkrCacheShape.end()), tilingData.row * 2),
    };
}
} // namespace mk::operators

MK_DEFINE_OP(rms_norm_rope_scatter,
    rmsNormRope::RmsNormRopeSctterTilingData,
    mk::operators::defineRmsNormRopeScatterSchema,
    mk::operators::RmsNormRopeScatterTilingFunc,
    {
        "rms_norm_rope_scatter",
        "rms_norm_rope_scatter",
        "./operators/rms_norm_rope_scatter/kernel/rms_norm_rope_scatter.cpp",
        blade::TileOpTypeVector,
    });