#include "register_layer_norm_v4.h"
#include "op_host/layer_norm_v4_tiling.h"
#include "blade.h"

#include <iostream>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineLayerNormV4Schema() {
    using namespace blade;
    auto op = schemaBuilder("layer_norm_v4")
                  .inputs("x", "normalized_shape", "gamma", "beta")
                  .outputs("y", "mean", "rstd");

    // y is exactly the same shape as x.
    op.output("y").shapeLike(op.input("x")).poolHint(MemoryPool::Recyclable);

    // mean/rstd keep the same rank as x with the normalized axes collapsed to 1.
    op.output("mean")
        .like(op.input("x"))
        .shape({dim("x", 0), cst(1)})
        .dtype(DType::F32)
        .poolHint(MemoryPool::Recyclable);
    op.output("rstd")
        .like(op.input("x"))
        .shape({dim("x", 0), cst(1)})
        .dtype(DType::F32)
        .poolHint(MemoryPool::Recyclable);

    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()})
        .reads("gamma", {axismap::all()})
        .reads("beta", {axismap::all()});
    op.outputTile("mean")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.outputTile("rstd")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()});

    op.inlineSync();
    return op;
}

// Helper: compute total number of elements of a TensorDesc shape.
static int64_t ShapeNumel(const std::vector<int64_t>& shape) {
    int64_t numel = 1;
    for (int64_t dim : shape) {
        numel *= dim;
    }
    return numel;
}

// Helper: build a TilingTensor from a TensorDesc.
static TilingTensor MakeTilingTensor(const blade::TensorDesc& desc) {
    std::vector<uint32_t> info(desc.shape.size());
    for (size_t i = 0; i < desc.shape.size(); ++i) {
        info[i] = static_cast<uint32_t>(desc.shape[i]);
    }
    return TilingTensor(desc.shape.size(), info);
}

static uint32_t MapDType(blade::DType dtype) {
    switch (dtype) {
        case blade::DType::F32:
            return TENSOR_DTYPE_FLOAT;
        case blade::DType::FP16:
            return TENSOR_DTYPE_FP16;
        case blade::DType::BF16:
            return TENSOR_DTYPE_BF16;
        default:
            return TENSOR_DTYPE_FP16;
    }
}

std::vector<blade::TileSize> LayerNormV4TilingFunc(
    const OpTilingContext& ctx,
    LayerNormV4CommonTilingData& tilingData) {

    const auto& xDesc = ctx.inputs[0];
    const auto& normShapeDesc = ctx.inputs[1];
    const auto& gammaDesc = ctx.inputs[2];
    const auto& betaDesc = ctx.inputs[3];

    TilingTensor xTensor = MakeTilingTensor(xDesc);
    TilingTensor normalizedShapeTensor = MakeTilingTensor(normShapeDesc);
    TilingTensor gammaTensor = MakeTilingTensor(gammaDesc);
    TilingTensor betaTensor = MakeTilingTensor(betaDesc);

    // Optional gamma/beta: an empty tensor means the parameter is absent.
    if (ShapeNumel(gammaDesc.shape) == 0) {
        gammaTensor = TilingTensor(0, {});
    }
    if (ShapeNumel(betaDesc.shape) == 0) {
        betaTensor = TilingTensor(0, {});
    }

    float epsilon = 1e-6f;
    auto epsIt = ctx.attrs.items.find("epsilon");
    if (epsIt != ctx.attrs.items.end()) {
        if (auto v = std::get_if<double>(&epsIt->second)) {
            epsilon = static_cast<float>(*v);
        }
    }

    uint32_t xDtype = MapDType(xDesc.dtype);
    uint32_t gammaDtype = MapDType(gammaDesc.dtype);
    uint32_t betaDtype = MapDType(betaDesc.dtype);

    Status status = LayerNormV4CommonTiling(
        xTensor, normalizedShapeTensor, gammaTensor, betaTensor,
        epsilon, &tilingData, xDtype, gammaDtype, betaDtype);
    if (status != OK_STATUS) {
        return {};
    }

    uint32_t numRow = tilingData.rowSize;
    uint32_t numCol = tilingData.colSize;
    uint32_t numBlocks = static_cast<uint32_t>(tilingData.numBlocks);
    uint32_t blockFactor = (numRow + numBlocks - 1) / numBlocks;

    return {
        TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(blockFactor),
                                           static_cast<int64_t>(numCol)}},
        TileSize{"mean", std::vector<int64_t>{static_cast<int64_t>(blockFactor), 1}},
        TileSize{"rstd", std::vector<int64_t>{static_cast<int64_t>(blockFactor), 1}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(layer_norm_v4,
    LayerNormV4CommonTilingData,
    mk::operators::defineLayerNormV4Schema,
    mk::operators::LayerNormV4TilingFunc,
    {
        "tiled_layer_norm_v4",
        "layer_norm_v4",
        "./operators/layer_norm_v4/kernel/layer_norm_v4.cpp",
        blade::TileOpTypeVector,
    }
);