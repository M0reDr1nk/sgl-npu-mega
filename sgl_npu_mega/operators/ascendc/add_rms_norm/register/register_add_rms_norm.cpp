#include "register_add_rms_norm.h"
#include "op_host/add_rms_norm_tiling.h"
#include "blade.h"

#include <iostream>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineAddRmsNormSchema() {
    using namespace blade;
    auto op = schemaBuilder("add_rms_norm").inputs("x1", "x2", "gamma").outputs("y","x","rstd");
    op.output("y").like(op.input("x1")).shape({dim("x1", 0), dim("x1", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("x").like(op.input("x1")).shape({dim("x1", 0), dim("x1", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("rstd")
        .dtype(DType::F32)
        .shape({dim("x1", 0), cst(1)})
        .poolHint(MemoryPool::Recyclable);
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()})
        .reads("gamma", {axismap::all()});
    op.outputTile("x")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()});
    op.outputTile("rstd")
        .tileDims("m", "n")
        .reads("x1", {axismap::dim("m"), axismap::all()})
        .reads("x2", {axismap::dim("m"), axismap::all()});

    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> AddRmsNormTilingFunc(
    const OpTilingContext &ctx,
    AddRmsNormForwardTilingData &tilingData) {

    const auto &inputShape = ctx.inputs[0].shape;
    auto numToken = static_cast<uint32_t>(inputShape[0]);
    auto hiddenSize = static_cast<uint32_t>(inputShape[1]);

    TilingTensor xShape(2, {numToken, hiddenSize});
    TilingTensor gammaShape(1, {hiddenSize});

    const float epsilon =
        static_cast<float>(ctx.attrs.get<double>("epsilon", 1e-5));
    uint32_t dType = 0;
    if (ctx.inputs[0].dtype == DType::BF16) {
        dType = 2;  // TENSOR_DTYPE_BF16
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dType = 1;  // TENSOR_DTYPE_FLOAT
    } else {
        throw std::runtime_error("[AddRmsNormTilingFunc]ctx.inputs[0].dtype unsupport");
    }
    if (ctx.inputs[0].dtype != ctx.inputs[1].dtype) {
        throw std::runtime_error("[AddRmsNormTilingFunc]ctx.inputs[0].dtype != ctx.inputs[1].dtype err");
    }

    AddRmsNormForwardTilingData fullTiling;
    AddRmsNormTiling(xShape, gammaShape, epsilon, &tilingData, dType);

    return {
        TileSize{"y", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(tilingData.numCol)}},
        TileSize{"x", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(tilingData.numCol)}},
        TileSize{"rstd", std::vector<int64_t>{static_cast<int64_t>(tilingData.blockFactor), static_cast<int64_t>(1)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(add_rms_norm,
    AddRmsNormForwardTilingData,
    mk::operators::defineAddRmsNormSchema,
    mk::operators::AddRmsNormTilingFunc,
    {
        "add_rms_norm", "add_rms_norm", "./operators/add_rms_norm/kernel/add_rms_norm.cpp", MK_KernelType::VEC, true,
    }
);
