#include <cassert>
#include "register_gather_v2.h"
#include "op_host/gather_v2_tiling.h"

#include "blade.h"

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineGatherV2Schema()
{
    using namespace blade;
    auto op = schemaBuilder("gather_v2").inputs("x", "index").outputs("y");
    op.output("y").like(op.input("x")).shape({dim("index", 0), dim("x", 1)});
    // op.coarse();
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::all(), axismap::all()})
        .reads("index", {axismap::dim("m")});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> GatherV2TilingFunc(
    const OpTilingContext& ctx,
    TileOps::GatherV2TilingData& tilingData)
{
    const auto& dataShape = ctx.inputs[0].shape;
    const auto& indicesShape = ctx.inputs[1].shape;

    int64_t gatherDimSize = dataShape.size() > 0 ? dataShape[0] : 1;
    int64_t innerSize = dataShape.size() > 1 ? dataShape[1] : 1;

    // Infer batchSize from index shape: 1D index → batchSize=1, 2D index → batchSize=index.shape[0]
    int64_t batchSize = indicesShape.size() > 1 ? indicesShape[0] : 1;
    int64_t indicesSize = indicesShape.size() > 1
                              ? indicesShape[1] // 2D: [batchSize, gatherSize]
                              : (indicesShape.size() > 0 ? indicesShape[0] : 1); // 1D: [numTokens]
    int64_t outerSize = 1;
    int64_t gatherSize = batchSize > 0 ? indicesSize / batchSize : indicesSize;

    // 根据 indices 的 dtype 设置 indicesDtypeSize
    switch (ctx.inputs[1].dtype) {
        case blade::DType::I32:
            tilingData.indicesDtypeSize = 4;
            break;
        case blade::DType::I64:
            tilingData.indicesDtypeSize = 8;
            break;
        default:
            // 默认使用 int64
            tilingData.indicesDtypeSize = 8;
            break;
    }

    // totalElements = total output rows = batchSize * outerSize * gatherSize
    // totalCore must be <= totalElements to ensure blockFactor >= 1
    int64_t totalElements = batchSize * outerSize * gatherSize;
    // Use a reasonable core count: min(totalElements, 24) for 24 AICores
    uint32_t totalCore = static_cast<uint32_t>(totalElements > 0 ? totalElements : 1);
    if (totalCore > 24) {
        totalCore = 24;
    }
    if (totalCore == 0) {
        totalCore = 1;
    }

    int64_t blockFactor = totalElements / totalCore;
    assert(blockFactor != 0 && "blockFactor cannot be zero");
    int64_t tailBlockFactor = totalElements - blockFactor * totalCore;

    int64_t ySize = totalElements * innerSize;

    int64_t ubSize = 192 * 1024;
    int64_t ubBlockSize = 32;
    int64_t dtypeSize = 2;  
    int64_t BUFFER_NUM = 2;
     int64_t INDICES_SIZE = 8192;
    int64_t ubAviable = (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / dtypeSize / BUFFER_NUM;

    tilingData.needCoreNum = tailBlockFactor;
    tilingData.batchSize = batchSize;
    tilingData.outerSize = outerSize;
    tilingData.gatherDimSize = gatherDimSize;
    tilingData.gatherSize = gatherSize;
    tilingData.innerSize = innerSize;
    tilingData.xSize = 0;
    tilingData.indicesSize = indicesSize;
    tilingData.ySize = ySize;
    tilingData.negativeIndexSupport = false;
    tilingData.perCoreElements = blockFactor;
    tilingData.lastCoreElements = tailBlockFactor;
    tilingData.maxElement = ubAviable;
    tilingData.indiceUbSize = INDICES_SIZE;
    tilingData.dtypeSize = dtypeSize;
    tilingData.supportOutOfBoundIndex = 0;
    
    mk_info("[gather_v2_tiling] needCoreNum=%ld, batchSize=%ld, outerSize=%ld, gatherDimSize=%ld, gatherSize=%ld, innerSize=%ld, blockFactor=%ld, tailBlockFactor=%ld, ySize=%ld, indicesDtypeSize=%ld\n",
        tilingData.needCoreNum,
        tilingData.batchSize,
        tilingData.outerSize,
        tilingData.gatherDimSize,
        tilingData.gatherSize,
        tilingData.innerSize,
        blockFactor,
        tailBlockFactor,
        tilingData.ySize,
        tilingData.indicesDtypeSize);

    if (tailBlockFactor == 0) {
        return {TileSize{"y", std::vector<int64_t>{blockFactor, innerSize}}};
    } else {
        std::vector<int64_t> rowSplits;
        for (int64_t t = 0; t < tailBlockFactor; t++) {
            rowSplits.push_back(blockFactor + 1);
        }
        for (int64_t t = tailBlockFactor; t < totalCore; t++) {
            rowSplits.push_back(blockFactor);
        }
        return {TileSize{"y", std::vector<std::vector<int64_t>>{rowSplits, {innerSize}}}};
    }
}
} // namespace mk::operators

MK_DEFINE_OP(gather_v2,
             TileOps::GatherV2TilingData,
             mk::operators::defineGatherV2Schema,
             mk::operators::GatherV2TilingFunc,
             {
        "gather_v2", "gather_v2", "./operators/gather_v2/kernel/gather_v2.cpp", blade::TileOpTypeVector,
    }
);