#include "register_rms_norm.h"
#include "op_host/rms_norm_tiling_data.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineRmsNormSchema() {
    using namespace blade;
    auto op = schemaBuilder("rms_norm").inputs("x", "gamma").outputs("y");
    op.output("y").like(op.input("x")).shape({dim("x", 0), dim("gamma", 0)}).poolHint(MemoryPool::Recyclable);
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()})
        .reads("gamma", {axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> RmsNormTilingFunc(
    const OpTilingContext &ctx,
    Mega::RmsNormForwardTilingData &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    uint32_t numToken = static_cast<uint32_t>(inputShape[0]);
    uint32_t hiddenSize = static_cast<uint32_t>(inputShape[1]);

    const auto &gammaShape = ctx.inputs[1].shape;
    uint32_t gammaDim = static_cast<uint32_t>(gammaShape[0]);

    int64_t headDimAttr = ctx.attrs.get<int64_t>("head_dim", 0);
    int64_t numHeadsAttr = ctx.attrs.get<int64_t>("num_heads", 0);

    // stride: per-head mode default = headDim, standard mode default = hiddenSize
    int64_t strideDefault = (headDimAttr > 0) ? headDimAttr : hiddenSize;
    uint32_t strideIn = static_cast<uint32_t>(ctx.attrs.get<int64_t>("stride", strideDefault));
    uint32_t offset = static_cast<uint32_t>(ctx.attrs.get<int64_t>("offset", 0));

    uint32_t blockFactor = 1;
    uint32_t gammaSize = gammaDim;
    if (headDimAttr > 0 && numHeadsAttr > 0) {
        blockFactor = static_cast<uint32_t>(numHeadsAttr);
        gammaSize = static_cast<uint32_t>(headDimAttr);
    }

    uint32_t xRows = numToken;
    uint32_t xCols = hiddenSize;
    if (headDimAttr > 0 && numHeadsAttr > 0) {
        xRows = numToken * static_cast<uint32_t>(numHeadsAttr);
        xCols = static_cast<uint32_t>(headDimAttr);
    }

    // Call the tiling computation using the original function
    Mega::TilingTensor xShape(2, {xRows, xCols});
    Mega::TilingTensor gammaShapeT(1, {gammaSize});
    Mega::RmsNormForwardTilingData fullTiling;
    const float epsilon =
        static_cast<float>(ctx.attrs.get<double>("epsilon", 1e-5));
    uint32_t dtype = 2; // BF16
    uint32_t tileSize = 1;

    Mega::RmsNormTiling(nullptr, nullptr, nullptr, nullptr,
        xShape, gammaShapeT, epsilon, &fullTiling, dtype, strideIn, offset, tileSize, blockFactor);

    // Copy relevant fields to our trivially-copyable struct
    tilingData.numRow = fullTiling.numRow;
    tilingData.numCol = fullTiling.numCol;
    tilingData.stride = fullTiling.stride;
    tilingData.batchSize = fullTiling.batchSize;
    tilingData.blockFactor = fullTiling.blockFactor;
    tilingData.rowFactor = fullTiling.rowFactor;
    tilingData.ubFactor = fullTiling.ubFactor;
    tilingData.epsilon = fullTiling.epsilon;
    tilingData.avgFactor = fullTiling.avgFactor;
    tilingData.tilingkey = fullTiling.tilingkey;
    tilingData.offset = fullTiling.offset;
    tilingData.tileSize = fullTiling.tileSize;

    if (headDimAttr > 0 && numHeadsAttr > 0) {
        return {TileSize{"y", std::vector<int64_t>{
            static_cast<int64_t>(1),
            static_cast<int64_t>(numHeadsAttr) * static_cast<int64_t>(headDimAttr)}}};
    }
    return {TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(fullTiling.blockFactor), static_cast<int64_t>(fullTiling.numCol)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(rms_norm,
    Mega::RmsNormForwardTilingData,
    mk::operators::defineRmsNormSchema,
    mk::operators::RmsNormTilingFunc,
    {
        "rms_norm_forward", "rms_norm", "./operators/rms_norm/kernel/rms_norm.cpp", blade::TileOpTypeVector,
    }
);
