#include "register_layer_norm_v4_a5.h"
#include "op_host/layer_norm_v4_a5_tiling.h"
#include "blade.h"

#include <climits>
#include <vector>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineLayerNormV4A5Schema()
{
    using namespace blade;
    auto op = schemaBuilder("layer_norm_v4_a5")
                  .inputs("x", "normalized_shape", "gamma", "beta")
                  .outputs("y", "mean", "rstd");
    op.output("y").shapeLike(op.input("x")).poolHint(MemoryPool::Recyclable);
    op.output("mean").like(op.input("x")).shape({dim("x", 0), cst(1)}).dtype(DType::F32)
        .poolHint(MemoryPool::Recyclable);
    op.output("rstd").like(op.input("x")).shape({dim("x", 0), cst(1)}).dtype(DType::F32)
        .poolHint(MemoryPool::Recyclable);
    
    op.outputTile("y").tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()})
        .reads("gamma", {axismap::all()}).reads("beta", {axismap::all()});
    op.outputTile("mean").tileDims("m", "n").reads("x", {axismap::dim("m"), axismap::all()});
    op.outputTile("rstd").tileDims("m", "n").reads("x", {axismap::dim("m"), axismap::all()});
    return op;
}

static uint64_t ShapeNumel(const std::vector<int64_t>& shape)
{
    uint64_t result = 1;
    for (int64_t dim : shape) {
        if (dim < 0 || (dim != 0 && result > UINT_MAX / static_cast<uint64_t>(dim))) return UINT64_MAX;
        result *= static_cast<uint64_t>(dim);
    }
    return result;
}

static uint32_t MapA5DType(blade::DType dtype)
{
    switch (dtype) {
        case blade::DType::F32: return LNV4_A5_FLOAT;
        case blade::DType::FP16: return LNV4_A5_FP16;
        case blade::DType::BF16: return LNV4_A5_BF16;
        default: return UINT32_MAX;
    }
}

std::vector<blade::TileSize> LayerNormV4A5TilingFunc(
    const OpTilingContext& ctx, LayerNormV4A5TilingData& tilingData)
{
    const auto& x = ctx.inputs[0];
    const auto& normalizedShape = ctx.inputs[1];
    const auto& gamma = ctx.inputs[2];
    const auto& beta = ctx.inputs[3];
    
    uint64_t normalizedRank = ShapeNumel(normalizedShape.shape);
    if (normalizedRank == 0 || normalizedRank == UINT64_MAX || normalizedRank > x.shape.size()) return {};

    size_t split = x.shape.size() - static_cast<size_t>(normalizedRank);
    uint64_t rows = 1;
    uint64_t cols = 1;
    for (size_t i = 0; i < split; ++i) rows *= static_cast<uint64_t>(x.shape[i]);
    for (size_t i = split; i < x.shape.size(); ++i) cols *= static_cast<uint64_t>(x.shape[i]);
    if (rows == 0 || cols == 0 || rows > UINT_MAX || cols > UINT_MAX) return {};

    uint64_t gammaNumel = ShapeNumel(gamma.shape);
    uint64_t betaNumel = ShapeNumel(beta.shape);
    bool gammaNull = gammaNumel == 0;
    bool betaNull = betaNumel == 0;
    if ((!gammaNull && gammaNumel != cols) || (!betaNull && betaNumel != cols)) return {};

    float epsilon = 1e-6f;
    auto epsIt = ctx.attrs.items.find("epsilon");
    if (epsIt != ctx.attrs.items.end()) {
        if (auto value = std::get_if<double>(&epsIt->second)) epsilon = static_cast<float>(*value);
    }
    
    uint32_t xDtype = MapA5DType(x.dtype);
    uint32_t gammaDtype = MapA5DType(gamma.dtype);
    uint32_t betaDtype = MapA5DType(beta.dtype);
    
    if (xDtype == UINT32_MAX || gammaDtype == UINT32_MAX || betaDtype == UINT32_MAX) {
        return {};
    }
    
    if (!MakeLayerNormV4A5Tiling(static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), epsilon,
                                 xDtype, gammaDtype, betaDtype, gammaNull, betaNull, tilingData)) {
        return {};
    }

    int64_t blockFactor = tilingData.aBlockFactor;
    return {
        TileSize{"y", std::vector<int64_t>{blockFactor, static_cast<int64_t>(cols)}},
        TileSize{"mean", std::vector<int64_t>{blockFactor, 1}},
        TileSize{"rstd", std::vector<int64_t>{blockFactor, 1}},
    };
}

} // namespace mk::operators

MK_DEFINE_OP(layer_norm_v4_a5,
    LayerNormV4A5TilingData,
    mk::operators::defineLayerNormV4A5Schema,
    mk::operators::LayerNormV4A5TilingFunc,
    {
        "tiled_layer_norm_v4_a5",
        "layer_norm_v4_a5",
        "./operators/layer_norm_v4_a5/kernel/layer_norm_v4_a5.cpp",
        blade::TileOpTypeVector,
    }
);