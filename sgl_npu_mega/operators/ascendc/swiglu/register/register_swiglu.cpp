#include "register_swiglu.h"
#include "op_host/swiglu_forward_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineSwigluForwardSchema()
{
    using namespace blade;
    auto op = schemaBuilder("swiglu_forward").inputs("input", "groupList").outputs("output");
    op.output("output").like(op.input("input")).shape({dim("input", 0), dim("input", 1), dim("input", 2) / 2});
    // op.coarse();
    const auto dimHalf = dim("input", 2) / 2;
    op.outputTile("output")
        .tileDims("e", "m", "d")
        .reads("input", {axismap::dim("e"), axismap::dim("m"), axismap::dim("d")})
        .reads("input", {axismap::dim("e"), axismap::dim("m"), axismap::offset("d", dimHalf)});
    op.inlineSync();
    return op;
}
blade::SchemaBuilder defineSwigluForwardSchema2d()
{
    using namespace blade;
    auto op = schemaBuilder("swiglu_forward_2d").inputs("input", "groupList").outputs("output");
    op.output("output").like(op.input("input")).shape({dim("input", 0), dim("input", 1) / 2});
    const auto dimHalf = dim("input", 1) / 2;
    op.outputTile("output")
        .tileDims("m", "d")
        .reads("input", {axismap::dim("m"), axismap::dim("d")})
        .reads("input", {axismap::dim("m"), axismap::offset("d", dimHalf)});
    op.inlineSync();
    return op;
}

// Shared tiling computation used by both swiglu_forward and swiglu_forward_mk.
// Fills opArgs with kernel tiling parameters from the input shape and dtype.
static void ComputeSwigluTilingArgs(const OpTilingContext& ctx, TileOps::SwiGluForwardTilingData& opArgs,
                                    uint32_t& rowLen, uint32_t& colLen)
{
    const auto& inputShape = ctx.inputs[0].shape;
    rowLen = static_cast<uint32_t>(inputShape[1]);
    uint32_t totalColLen = static_cast<uint32_t>(inputShape[2]);
    colLen = totalColLen / 2;

    uint32_t dataType;
    if (ctx.inputs[0].dtype == DType::BF16) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_BF16;
    } else if (ctx.inputs[0].dtype == DType::FP16) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_FLOAT16;
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_FLOAT;
    } else {
        throw std::runtime_error("SwiGluForwardTiling: unsupported dtype");
    }

    std::vector<int64_t> inShape = {static_cast<int64_t>(rowLen), static_cast<int64_t>(totalColLen)};
    // TileOps::SwiGluForwardTilingData fullTilingData;
    uint32_t tileCount = 24;
    uint32_t dim = -1;

    uint32_t ret =
        TileOps::SwiGluForwardTiling(inShape, nullptr, nullptr, nullptr, dataType, opArgs, tileCount, dim);

    if (ret != 0) {
        throw std::runtime_error("SwiGluForwardTiling error (ret=" + std::to_string(ret) + ")");
    }
    //
    // opArgs.fields[0] = fullTilingData.rowLen;
    // opArgs.fields[1] = fullTilingData.colLen;
    // opArgs.fields[2] = fullTilingData.colLenPerTile;
    // opArgs.fields[3] = fullTilingData.tileNumPerLine;
    // opArgs.fields[4] = fullTilingData.basicRowLen;
    // opArgs.fields[5] = fullTilingData.basicColLen;
    // opArgs.fields[6] = fullTilingData.dataType;
    // opArgs.fields[7] = static_cast<uint64_t>(inputShape[0]);  // numGroups = expertNum
}

static void ComputeSwigluTilingArgs2D(const OpTilingContext& ctx, TileOps::SwiGluForwardTilingData& opArgs,
                                    uint32_t& rowLen, uint32_t& colLen)
{
    const auto& inputShape = ctx.inputs[0].shape;
    rowLen = static_cast<uint32_t>(inputShape[0]);
    uint32_t totalColLen = static_cast<uint32_t>(inputShape[1]);
    colLen = totalColLen / 2;

    uint32_t dataType;
    if (ctx.inputs[0].dtype == DType::BF16) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_BF16;
    } else if (ctx.inputs[0].dtype == DType::FP16) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_FLOAT16;
    } else if (ctx.inputs[0].dtype == DType::F32) {
        dataType = TileOps::DATA_TYPE::TENSOR_DTYPE_FLOAT;
    } else {
        throw std::runtime_error("SwiGluForwardTiling: unsupported dtype");
    }

    std::vector<int64_t> inShape = {static_cast<int64_t>(rowLen), static_cast<int64_t>(totalColLen)};
    // TileOps::SwiGluForwardTilingData fullTilingData;
    uint32_t tileCount = 24;
    uint32_t dim = -1;

    uint32_t ret =
        TileOps::SwiGluForwardTiling(inShape, nullptr, nullptr, nullptr, dataType, opArgs, tileCount, dim);

    if (ret != 0) {
        throw std::runtime_error("SwiGluForwardTiling error (ret=" + std::to_string(ret) + ")");
    }
    // The 2D graph assigns one output row to each tile. The kernel uses this
    // value to select the row it processes, but the shared tiler leaves it 0.
    opArgs.rowLenPerTile = 1;

    // opArgs.fields[0] = fullTilingData.rowLen;
    // opArgs.fields[1] = fullTilingData.colLen;
    // opArgs.fields[2] = fullTilingData.colLenPerTile;
    // opArgs.fields[3] = fullTilingData.tileNumPerLine;
    // opArgs.fields[4] = fullTilingData.basicRowLen;
    // opArgs.fields[5] = fullTilingData.basicColLen;
    // opArgs.fields[6] = fullTilingData.dataType;
    // opArgs.fields[7] = static_cast<uint64_t>(inputShape[0]);  // numGroups = expertNum

}


// swiglu_forward: one MK tile per expert, framework distributes tiles across AICores.
std::vector<blade::TileSize> SwigluForwardTilingFunc(const OpTilingContext& ctx, TileOps::SwiGluForwardTilingData& opArgs)
{
    uint32_t rowLen, colLen;
    if (ctx.inputs[0].shape.size() == 3) {
        ComputeSwigluTilingArgs(ctx, opArgs, rowLen, colLen);
        auto outputShape = ctx.outputs[0].shape;
        std::vector<int64_t> outShape{1, outputShape[1], outputShape[2]};
        return {blade::TileSize{"output", outShape}};
    } else {
        ComputeSwigluTilingArgs2D(ctx, opArgs, rowLen, colLen);
        auto outputShape = ctx.outputs[0].shape;
        std::vector<int64_t> outShape{1, outputShape[1]};
        return {blade::TileSize{"output", outShape}};
    }

}

}  // namespace mk::operators

MK_DEFINE_OP(swiglu_forward, TileOps::SwiGluForwardTilingData, mk::operators::defineSwigluForwardSchema,
             mk::operators::SwigluForwardTilingFunc,
             {
                 "swiglu_forward",
                 "swiglu",
                 "./operators/swiglu_forward/kernel/swiglu.cpp",
                 blade::TileOpTypeVector,
             });

MK_DEFINE_OP(swiglu_forward_2d, TileOps::SwiGluForwardTilingData, mk::operators::defineSwigluForwardSchema2d,
             mk::operators::SwigluForwardTilingFunc,
             {
                 "swiglu_forward",
                 "swiglu",
                 "./operators/swiglu_forward/kernel/swiglu.cpp",
                 blade::TileOpTypeVector,
             });