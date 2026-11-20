#include "register_moe_sort_expertidx_and_token_count.h"
#include "op_host/moe_sort_expertidx_and_token_count_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineMoeSortExpertIdxAndTokenCountSchema() {
    using namespace mk;
    int64_t expertNum = 256;
    auto op = schemaBuilder("moe_sort_expertidx_and_token_count")
        .inputs("expertIdx")
        .outputs("sortExpertAndTokenCount", "expandedRowIdx", "expertTokensCountOrCumsum", "activeExperts");
    op.output("sortExpertAndTokenCount").shape({dim("expertIdx", 0) * dim("expertIdx", 1) *2 + expertNum*2}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("expandedRowIdx").shape({dim("expertIdx", 0) * dim("expertIdx", 1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("expertTokensCountOrCumsum").shape({cst(256)}).dtype(DType::I64).poolHint(MemoryPool::Recyclable);
    op.output("activeExperts").shape({cst(257)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.coarse();
    return op;
}

static inline void CopyTilingFromTileOps(
    const ::TileOps::MoeSortExpertIdxAndTokenCountTilingData &src,
    MoeSortExpertIdxAndTokenCountOpArgs &dst) {
    // void* placeholder fields (x, expertIdx, expertIdx, expandedX, expandedRowIdx,
    // expandedExpertIdx, workspace, assist) are set to nullptr in tiling.
    // They will be populated from ios[] by the kernel — not from args.
    dst.coreNum = src.coreNum;
    dst.n = src.n;
    dst.cols = src.cols;
    dst.k = src.k;
    dst.expertStart = src.expertStart;
    dst.expertEnd = src.expertEnd;
    dst.actualExpertNum = src.actualExpertNum;
    dst.expertNum = src.expertNum;
    dst.expertTokensNumType = src.expertTokensNumType;
    dst.expertTokensNumFlag = src.expertTokensNumFlag;
    dst.dropPadMode = src.dropPadMode;
    dst.rowIdxType = src.rowIdxType;
    dst.quantMode = src.quantMode;
    dst.isInputScale = src.isInputScale;
    dst.isInputOffset = src.isInputOffset;
    dst.gatherFirstFullload = src.gatherFirstFullload;
    dst.activeNum = src.activeNum;
    dst.expertCapacity = src.expertCapacity;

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

    dst.expertTokensCountParamsOp.needCoreNum = src.expertTokensCountParamsOp.needCoreNum;
    dst.expertTokensCountParamsOp.perCoreElements = src.expertTokensCountParamsOp.perCoreElements;
    dst.expertTokensCountParamsOp.lastCoreElements = src.expertTokensCountParamsOp.lastCoreElements;
    dst.expertTokensCountParamsOp.perCoreLoops = src.expertTokensCountParamsOp.perCoreLoops;
    dst.expertTokensCountParamsOp.perCorePerLoopElements = src.expertTokensCountParamsOp.perCorePerLoopElements;
    dst.expertTokensCountParamsOp.perCoreLastLoopElements = src.expertTokensCountParamsOp.perCoreLastLoopElements;
    dst.expertTokensCountParamsOp.lastCoreLoops = src.expertTokensCountParamsOp.lastCoreLoops;
    dst.expertTokensCountParamsOp.lastCorePerLoopElements = src.expertTokensCountParamsOp.lastCorePerLoopElements;
    dst.expertTokensCountParamsOp.lastCoreLastLoopElements = src.expertTokensCountParamsOp.lastCoreLastLoopElements;

    dst.tilingkey = src.tilingkey;
}

std::vector<mk::TileSize> MoeSortExpertIdxAndTokenCountTilingFunc(
    const OpTilingContext &ctx,
    MoeSortExpertIdxAndTokenCountOpArgs &tilingData) {

    // Build input shapes for DoTiling (only first 3 inputs: x, expertIdx, expertIdx)
    std::vector<::TileOps::MoeSortExpertIdxAndTokenCountTensorShape> inputShapes;
    for (size_t i = 0; i < 1 && i < ctx.inputs.size(); i++) {
        ::TileOps::MoeSortExpertIdxAndTokenCountTensorShape ts;
        ts.DimInfo = std::vector<int64_t>(ctx.inputs[i].shape.begin(), ctx.inputs[i].shape.end());
        inputShapes.push_back(ts);
    }

    // DoTiling expects 3 output shapes. Build them from input shapes:
    // Output 0: expandedX [n*k, cols], Output 1: expandedRowIdx [n*k], Output 2: expandedExpertIdx [n*k]
    int64_t n = ctx.inputs[0].shape[0];  // expertIdx rows
    int64_t k = ctx.inputs[0].shape[1];  // expertIdx cols (= topK)
    int64_t totalLength = n * k;
    int64_t expertNum = 256;

    std::vector<::TileOps::MoeSortExpertIdxAndTokenCountTensorShape> outputShapes;
    ::TileOps::MoeSortExpertIdxAndTokenCountTensorShape workspaceShape;
    workspaceShape.DimInfo = {totalLength*2+expertNum*2};
    outputShapes.push_back(workspaceShape);
    ::TileOps::MoeSortExpertIdxAndTokenCountTensorShape expandedRowIdxShape;
    expandedRowIdxShape.DimInfo = {totalLength};
    outputShapes.push_back(expandedRowIdxShape);
    ::TileOps::MoeSortExpertIdxAndTokenCountTensorShape expandedExpertTokensCountShape;
    expandedExpertTokensCountShape.DimInfo = {expertNum};
    outputShapes.push_back(expandedExpertTokensCountShape);

    // active_rows: number of active tokens, derived from expertIdx.shape[0]
    int64_t activeRows = ctx.inputs[0].shape[0];
    ::TileOps::MoeSortExpertIdxAndTokenCountTilingData fullTiling;
    ::TileOps::MoeSortExpertIdxAndTokenCountTilingBase tilingBase;
    tilingBase.DoTiling(&fullTiling, "moe_sort_expertidx_and_token_count",
                        static_cast<size_t>(activeRows), inputShapes, outputShapes);

    CopyTilingFromTileOps(fullTiling, tilingData);

    // Return a single TileSize for the 1 declared output (expandedX).
    // The kernel uses tileIdx/tileNum for multi-core parallelism internally.
    // We need tCnt = coreNum so enough AICore tiles are dispatched.
    // Split the output M dimension into coreNum stripes to create coreNum tiles.
    int64_t activeCoreNum = 1;
        
    // if (activeCoreNum <= 0) activeCoreNum = 1;
    int64_t perCoreM = (totalLength + activeCoreNum - 1) / activeCoreNum;
    int64_t expertTokensCountOrCumsumLength = ((tilingData.expertEnd - tilingData.expertStart) + activeCoreNum - 1) / activeCoreNum;
    int64_t workspaceLength = ((totalLength*2+expertNum*2) + activeCoreNum - 1) / activeCoreNum;

    std::vector<mk::TileSize> tiles;
    for (int64_t i = 0; i < activeCoreNum; i++) {
        tiles.push_back(mk::TileSize{"sortExpertAndTokenCount", std::vector<int64_t>{workspaceLength}});
        tiles.push_back(mk::TileSize{"expandedRowIdx", std::vector<int64_t>{perCoreM}});
        tiles.push_back(mk::TileSize{"expertTokensCountOrCumsum", std::vector<int64_t>{expertTokensCountOrCumsumLength}});
        tiles.push_back(mk::TileSize{"activeExperts", std::vector<int64_t>{expertNum + 1}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_sort_expertidx_and_token_count,
    mk::operators::MoeSortExpertIdxAndTokenCountOpArgs,
    mk::operators::defineMoeSortExpertIdxAndTokenCountSchema,
    mk::operators::MoeSortExpertIdxAndTokenCountTilingFunc,
    {
        "moe_sort_expertidx_and_token_count", "moe_sort_expertidx_and_token_count", "./operators/moe_sort_expertidx_and_token_count/kernel/moe_sort_expertidx_and_token_count.cpp", mk::TileOpTypeVector,
    }
);
