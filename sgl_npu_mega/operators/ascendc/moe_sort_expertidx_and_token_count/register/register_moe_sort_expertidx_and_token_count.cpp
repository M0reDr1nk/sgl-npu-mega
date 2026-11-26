#include "register_moe_sort_expertidx_and_token_count.h"
#include "op_host/moe_sort_expertidx_and_token_count_tiling.h"
#include "blade.h"

#include <stdexcept>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeSortExpertIdxAndTokenCountSchema() {
    using namespace blade;
    const auto totalRows = dim("expertIdx", 0) * dim("expertIdx", 1);
    const auto alignedRows =
        ((totalRows + cst(7)) / cst(8)) * cst(8);
    const auto alignedExperts =
        ((attr("num_experts") + cst(7)) / cst(8)) * cst(8);
    auto op = schemaBuilder("moe_sort_expertidx_and_token_count")
        .inputs("expertIdx")
        .outputs("sortExpertAndTokenCount", "expandedRowIdx", "localExpertCumsum", "activeExperts");
    op.output("sortExpertAndTokenCount")
        .shape({alignedRows * cst(2) + alignedExperts + cst(1)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);
    op.output("expandedRowIdx").shape({dim("expertIdx", 0) * dim("expertIdx", 1)}).dtype(DType::I32).poolHint(MemoryPool::Recyclable);
    op.output("localExpertCumsum")
        .shape({attr("num_experts")})
        .dtype(DType::I64)
        .poolHint(MemoryPool::Recyclable);
    op.output("activeExperts")
        .shape({attr("num_experts") + cst(1)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);
    op.coarse();
    op.inlineSync();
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
    dst.enableMoeSortHistogram = src.enableMoeSortHistogram;
    dst.enableMoeSortVecCumsum = src.enableMoeSortVecCumsum;
}

std::vector<blade::TileSize> MoeSortExpertIdxAndTokenCountTilingFunc(
    const OpTilingContext &ctx,
    MoeSortExpertIdxAndTokenCountOpArgs &tilingData) {

    constexpr int64_t kMaxExperts = 4096;
    if (ctx.inputs.size() != 1 || ctx.inputs[0].shape.size() != 2 ||
        ctx.inputs[0].dtype != DType::I32) {
        throw std::runtime_error(
            "moe_sort_expertidx_and_token_count expects expertIdx[N,K] I32");
    }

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
    int64_t expertNum = ctx.attrs.get<int64_t>("num_experts", 0);
    if (n <= 0 || k <= 0 || expertNum <= 0 || expertNum > kMaxExperts) {
        throw std::runtime_error(
            "invalid token, top-k, or num_experts for moe sort");
    }

    std::vector<::TileOps::MoeSortExpertIdxAndTokenCountTensorShape> outputShapes;
    ::TileOps::MoeSortExpertIdxAndTokenCountTensorShape workspaceShape;
    const int64_t alignedRows = ((totalLength + 7) / 8) * 8;
    const int64_t alignedExperts = ((expertNum + 7) / 8) * 8;
    const int64_t workspaceElements =
        alignedRows * 2 + alignedExperts + 1;
    workspaceShape.DimInfo = {workspaceElements};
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
    if (tilingBase.DoTiling(&fullTiling, "moe_sort_expertidx_and_token_count",
            expertNum, static_cast<size_t>(activeRows), inputShapes,
            outputShapes) != ::TileOps::TilingStatus::TILING_SUCCESS) {
        throw std::runtime_error("moe sort tiling failed");
    }

    CopyTilingFromTileOps(fullTiling, tilingData);

    // Return a single TileSize for the 1 declared output (expandedX).
    // The kernel uses tileIdx/tileNum for multi-core parallelism internally.
    // We need tCnt = coreNum so enough AICore tiles are dispatched.
    // Split the output M dimension into coreNum stripes to create coreNum tiles.
    int64_t activeCoreNum = 1;
        
    // if (activeCoreNum <= 0) activeCoreNum = 1;
    int64_t perCoreM = (totalLength + activeCoreNum - 1) / activeCoreNum;
    int64_t localExpertCumsumLength =
        ((tilingData.expertEnd - tilingData.expertStart) + activeCoreNum - 1) /
        activeCoreNum;
    int64_t workspaceLength =
        (workspaceElements + activeCoreNum - 1) / activeCoreNum;

    std::vector<blade::TileSize> tiles;
    for (int64_t i = 0; i < activeCoreNum; i++) {
        tiles.push_back(blade::TileSize{"sortExpertAndTokenCount", std::vector<int64_t>{workspaceLength}});
        tiles.push_back(blade::TileSize{"expandedRowIdx", std::vector<int64_t>{perCoreM}});
        tiles.push_back(blade::TileSize{"localExpertCumsum", std::vector<int64_t>{localExpertCumsumLength}});
        tiles.push_back(blade::TileSize{"activeExperts", std::vector<int64_t>{expertNum + 1}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_sort_expertidx_and_token_count,
    mk::operators::MoeSortExpertIdxAndTokenCountOpArgs,
    mk::operators::defineMoeSortExpertIdxAndTokenCountSchema,
    mk::operators::MoeSortExpertIdxAndTokenCountTilingFunc,
    {
        "moe_sort_expertidx_and_token_count", "moe_sort_expertidx_and_token_count", "./operators/moe_sort_expertidx_and_token_count/kernel/moe_sort_expertidx_and_token_count.cpp", blade::TileOpTypeVector,
    }
);
