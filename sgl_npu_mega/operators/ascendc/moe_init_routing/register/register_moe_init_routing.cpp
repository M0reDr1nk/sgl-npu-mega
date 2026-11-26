#include "register_moe_init_routing.h"
#include "op_host/moe_init_routing_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeInitRoutingSchema() {
    using namespace blade;
    // Framework bindOpHandles: all inputs then all outputs.
    // ios layout: [0]=x, [1]=rowIdx, [2]=expertIdx, [3]=workspace,
    //             [4]=expandedX, [5]=expandedRowIdx, [6]=expandedExpertIdx
    // assist is a const __gm__ array built into the kernel binary (moe_common.h) —
    // NOT passed via ios[].
    auto op = schemaBuilder("moe_init_routing")
        .inputs("x", "rowIdx", "expertIdx", "workspace")
        .outputs("expandedX", "expandedRowIdx", "expandedExpertIdx");
    op.output("expandedX").like(op.input("x")).shape({dim("expertIdx", 0) * dim("expertIdx", 1), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("expandedRowIdx").shape({dim("expertIdx", 0) * dim("expertIdx", 1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("expandedExpertIdx").shape({dim("expertIdx", 0) * dim("expertIdx", 1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.outputTile("expandedX")
        .tileDims("m", "n")
        .reads("x", {axismap::all(), axismap::all()})
        .reads("rowIdx", {axismap::all(), axismap::all()})
        .reads("expertIdx", {axismap::all(), axismap::all()});
    op.outputTile("expandedRowIdx")
        .tileDims("m")
        .reads("rowIdx", {axismap::all(), axismap::all()});
    op.outputTile("expandedExpertIdx")
        .tileDims("m")
        .reads("expertIdx", {axismap::all(), axismap::all()});
    return op;
}

static inline void CopyTilingFromTileOps(
    const ::TileOps::MoeInitRoutingTilingData &src,
    MoeInitRoutingOpArgs &dst) {
    // void* placeholder fields (x, rowIdx, expertIdx, expandedX, expandedRowIdx,
    // expandedExpertIdx, workspace, assist) are set to nullptr in tiling.
    // They will be populated from ios[] by the kernel — not from args.
    dst.coreNum = src.coreNum;
    dst.n = src.n;
    dst.cols = src.cols;
    dst.k = src.k;

    dst.vbsComputeParamsOp.needCoreNum = src.vbsComputeParamsOp.needCoreNum;
    dst.vbsComputeParamsOp.perCoreElements = src.vbsComputeParamsOp.perCoreElements;
    dst.vbsComputeParamsOp.perCoreLoops = src.vbsComputeParamsOp.perCoreLoops;
    dst.vbsComputeParamsOp.perCorePerLoopElements = src.vbsComputeParamsOp.perCorePerLoopElements;
    dst.vbsComputeParamsOp.perCoreLastLoopElements = src.vbsComputeParamsOp.perCoreLastLoopElements;
    dst.vbsComputeParamsOp.lastCoreElements = src.vbsComputeParamsOp.lastCoreElements;
    dst.vbsComputeParamsOp.lastCoreLoops = src.vbsComputeParamsOp.lastCoreLoops;
    dst.vbsComputeParamsOp.lastCorePerLoopElements = src.vbsComputeParamsOp.lastCorePerLoopElements;
    dst.vbsComputeParamsOp.lastCoreLastLoopElements = src.vbsComputeParamsOp.lastCoreLastLoopElements;
    dst.vbsComputeParamsOp.oneLoopMaxElements = src.vbsComputeParamsOp.oneLoopMaxElements;

    dst.vmsMiddleComputeParamsOp.needCoreNum = src.vmsMiddleComputeParamsOp.needCoreNum;

    dst.sortOutComputeParamsOp.oneLoopMaxElements = src.sortOutComputeParamsOp.oneLoopMaxElements;

    dst.srcToDstComputeParamsOp.needCoreNum = src.srcToDstComputeParamsOp.needCoreNum;
    dst.srcToDstComputeParamsOp.activateRows = src.srcToDstComputeParamsOp.activateRows;
    dst.srcToDstComputeParamsOp.perCoreRows = src.srcToDstComputeParamsOp.perCoreRows;
    dst.srcToDstComputeParamsOp.perCoreK = src.srcToDstComputeParamsOp.perCoreK;
    dst.srcToDstComputeParamsOp.perCorePerLoopK = src.srcToDstComputeParamsOp.perCorePerLoopK;
    dst.srcToDstComputeParamsOp.perCoreLastLoopK = src.srcToDstComputeParamsOp.perCoreLastLoopK;
    dst.srcToDstComputeParamsOp.perCorePerLoopRows = src.srcToDstComputeParamsOp.perCorePerLoopRows;
    dst.srcToDstComputeParamsOp.perCoreLastLoopRows = src.srcToDstComputeParamsOp.perCoreLastLoopRows;
    dst.srcToDstComputeParamsOp.lastCoreRows = src.srcToDstComputeParamsOp.lastCoreRows;
    dst.srcToDstComputeParamsOp.lastCoreK = src.srcToDstComputeParamsOp.lastCoreK;
    dst.srcToDstComputeParamsOp.lastCorePerLoopK = src.srcToDstComputeParamsOp.lastCorePerLoopK;
    dst.srcToDstComputeParamsOp.lastCoreLastLoopK = src.srcToDstComputeParamsOp.lastCoreLastLoopK;
    dst.srcToDstComputeParamsOp.lastCorePerLoopRows = src.srcToDstComputeParamsOp.lastCorePerLoopRows;
    dst.srcToDstComputeParamsOp.lastCoreLastLoopRows = src.srcToDstComputeParamsOp.lastCoreLastLoopRows;
    dst.srcToDstComputeParamsOp.maxColsOneLoop = src.srcToDstComputeParamsOp.maxColsOneLoop;
    dst.srcToDstComputeParamsOp.splitFlag = src.srcToDstComputeParamsOp.splitFlag;

    dst.gatherOutComputeParamsOp.needCoreNum = src.gatherOutComputeParamsOp.needCoreNum;
    dst.gatherOutComputeParamsOp.activateRows = src.gatherOutComputeParamsOp.activateRows;
    dst.gatherOutComputeParamsOp.perCoreRows = src.gatherOutComputeParamsOp.perCoreRows;
    dst.gatherOutComputeParamsOp.perCoreK = src.gatherOutComputeParamsOp.perCoreK;
    dst.gatherOutComputeParamsOp.perCorePerLoopK = src.gatherOutComputeParamsOp.perCorePerLoopK;
    dst.gatherOutComputeParamsOp.perCoreLastLoopK = src.gatherOutComputeParamsOp.perCoreLastLoopK;
    dst.gatherOutComputeParamsOp.perCorePerLoopRows = src.gatherOutComputeParamsOp.perCorePerLoopRows;
    dst.gatherOutComputeParamsOp.perCoreLastLoopRows = src.gatherOutComputeParamsOp.perCoreLastLoopRows;
    dst.gatherOutComputeParamsOp.lastCoreRows = src.gatherOutComputeParamsOp.lastCoreRows;
    dst.gatherOutComputeParamsOp.lastCoreK = src.gatherOutComputeParamsOp.lastCoreK;
    dst.gatherOutComputeParamsOp.lastCorePerLoopK = src.gatherOutComputeParamsOp.lastCorePerLoopK;
    dst.gatherOutComputeParamsOp.lastCoreLastLoopK = src.gatherOutComputeParamsOp.lastCoreLastLoopK;
    dst.gatherOutComputeParamsOp.lastCorePerLoopRows = src.gatherOutComputeParamsOp.lastCorePerLoopRows;
    dst.gatherOutComputeParamsOp.lastCoreLastLoopRows = src.gatherOutComputeParamsOp.lastCoreLastLoopRows;
    dst.gatherOutComputeParamsOp.maxColsOneLoop = src.gatherOutComputeParamsOp.maxColsOneLoop;
    dst.gatherOutComputeParamsOp.splitFlag = src.gatherOutComputeParamsOp.splitFlag;

    dst.tilingkey = src.tilingkey;
}

std::vector<blade::TileSize> MoeInitRoutingTilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingOpArgs &tilingData) {

    // Build input shapes for DoTiling (only first 3 inputs: x, rowIdx, expertIdx)
    std::vector<::TileOps::MoeInitRoutingTensorShape> inputShapes;
    for (size_t i = 0; i < 3 && i < ctx.inputs.size(); i++) {
        ::TileOps::MoeInitRoutingTensorShape ts;
        ts.DimInfo = std::vector<int64_t>(ctx.inputs[i].shape.begin(), ctx.inputs[i].shape.end());
        inputShapes.push_back(ts);
    }

    // DoTiling expects 3 output shapes. Build them from input shapes:
    // Output 0: expandedX [n*k, cols], Output 1: expandedRowIdx [n*k], Output 2: expandedExpertIdx [n*k]
    int64_t n = ctx.inputs[2].shape[0];  // expertIdx rows
    int64_t k = ctx.inputs[2].shape[1];  // expertIdx cols (= topK)
    int64_t cols = ctx.inputs[0].shape[1];  // x cols (= hidden_size)
    int64_t totalLength = n * k;

    std::vector<::TileOps::MoeInitRoutingTensorShape> outputShapes;
    ::TileOps::MoeInitRoutingTensorShape expandedXShape;
    expandedXShape.DimInfo = {totalLength, cols};
    outputShapes.push_back(expandedXShape);
    ::TileOps::MoeInitRoutingTensorShape expandedRowIdxShape;
    expandedRowIdxShape.DimInfo = {totalLength};
    outputShapes.push_back(expandedRowIdxShape);
    ::TileOps::MoeInitRoutingTensorShape expandedExpertIdxShape;
    expandedExpertIdxShape.DimInfo = {totalLength};
    outputShapes.push_back(expandedExpertIdxShape);

    // active_rows: number of active tokens, derived from expertIdx.shape[0]
    int64_t activeRows = ctx.inputs[2].shape[0];
    ::TileOps::MoeInitRoutingTilingData fullTiling;
    ::TileOps::MoeInitRoutingTilingBase tilingBase;
    tilingBase.DoTiling(&fullTiling, "moe_init_routing",
                        static_cast<size_t>(activeRows), inputShapes, outputShapes);

    CopyTilingFromTileOps(fullTiling, tilingData);

    // Return a single TileSize for the 1 declared output (expandedX).
    // The kernel uses tileIdx/tileNum for multi-core parallelism internally.
    // We need tCnt = coreNum so enough AICore tiles are dispatched.
    // Split the output M dimension into coreNum stripes to create coreNum tiles.
    int64_t activeCoreNum = (tilingData.tilingkey == 0)
        ? tilingData.gatherOutComputeParamsOp.needCoreNum
        : tilingData.srcToDstComputeParamsOp.needCoreNum;
    if (activeCoreNum <= 0) activeCoreNum = 1;
    int64_t perCoreM = (totalLength + activeCoreNum - 1) / activeCoreNum;

    std::vector<blade::TileSize> tiles;
    for (int64_t i = 0; i < activeCoreNum; i++) {
        tiles.push_back(blade::TileSize{"expandedX", std::vector<int64_t>{perCoreM, cols}});
        tiles.push_back(blade::TileSize{"expandedRowIdx", std::vector<int64_t>{perCoreM}});
        tiles.push_back(blade::TileSize{"expandedExpertIdx", std::vector<int64_t>{perCoreM}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_init_routing,
    mk::operators::MoeInitRoutingOpArgs,
    mk::operators::defineMoeInitRoutingSchema,
    mk::operators::MoeInitRoutingTilingFunc,
    {
        "moe_init_routing", "moe_init_routing", "./operators/moe_init_routing/kernel/moe_init_routing.cpp", blade::TileOpTypeVector,
    }
);
