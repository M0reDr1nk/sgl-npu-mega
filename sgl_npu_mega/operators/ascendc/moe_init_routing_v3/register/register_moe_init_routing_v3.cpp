#include "register_moe_init_routing_v3.h"
#include "op_host/moe_init_routing_v3_tiling.h"
#include "blade.h"
#include "common/get_core_num.h"
#include "graph/tile_graph/row_tile.h"

#include <stdexcept>

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineMoeInitRoutingV3Schema() {
    using namespace blade;
    auto op = schemaBuilder("moe_init_routing_v3")
        .inputs("x", "expertIdx", "expandedRowIdx", "sortExpertAndTokenCount")
        .outputs("expandedX", "expandedScale");
    op.output("expandedX").shape({dim("expertIdx", 0) * dim("expertIdx", 1), dim("x", 1)}).dtype(DType::FP8_E4M3).poolHint(MemoryPool::Recyclable);
    // One E8M0 scale per 32 activations, stored as adjacent pairs, so the row width
    // is 2 * ceil(cols / 64). This MUST be ceil: the kernel derives
    // scaleCols_ = CeilAlign(CeilDiv(cols, 32), 2) == 2 * ceil(cols / 64), so a floor
    // formula here under-declares the row by 2 B for every cols that is not a
    // multiple of 64 and the kernel then writes past the tensor.
    op.output("expandedScale").shape({dim("expertIdx", 0) * dim("expertIdx", 1), (dim("x", 1) + cst(63)) / cst(64), cst(2)}).dtype(DType::FP8_E8M0).poolHint(MemoryPool::Recyclable);
    op.coarse();
    op.inlineSync();
    return op;
}

static inline void CopyTilingFromTileOps(
    const ::TileOps::MoeInitRoutingV3TilingData &src,
    MoeInitRoutingV3OpArgs &dst) {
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

    dst.gatherOutComputeParamsOp.needCoreNum = src.gatherOutComputeParamsOp.needCoreNum;
    dst.gatherOutComputeParamsOp.perCoreIndicesElements = src.gatherOutComputeParamsOp.perCoreIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreIndicesElements = src.gatherOutComputeParamsOp.lastCoreIndicesElements;
    dst.gatherOutComputeParamsOp.perCoreIndicesLoops = src.gatherOutComputeParamsOp.perCoreIndicesLoops;
    dst.gatherOutComputeParamsOp.perCorePerLoopIndicesElements = src.gatherOutComputeParamsOp.perCorePerLoopIndicesElements;
    dst.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements = src.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreIndicesLoops = src.gatherOutComputeParamsOp.lastCoreIndicesLoops;
    dst.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements = src.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements;
    dst.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements = src.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements;
    dst.gatherOutComputeParamsOp.colsLoops = src.gatherOutComputeParamsOp.colsLoops;
    dst.gatherOutComputeParamsOp.perLoopCols = src.gatherOutComputeParamsOp.perLoopCols;
    dst.gatherOutComputeParamsOp.lastLoopCols = src.gatherOutComputeParamsOp.lastLoopCols;
    dst.gatherOutComputeParamsOp.activeNum = src.gatherOutComputeParamsOp.activeNum;
    dst.gatherOutComputeParamsOp.xCopyInQueueBufferNum = src.gatherOutComputeParamsOp.xCopyInQueueBufferNum;
    dst.gatherOutComputeParamsOp.useCompactGatherOutDropPad = src.gatherOutComputeParamsOp.useCompactGatherOutDropPad;

    dst.tilingkey = src.tilingkey;
}

std::vector<blade::TileSize> MoeInitRoutingV3TilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingV3OpArgs &tilingData) {

    constexpr int64_t kMaxExperts = 4096;
    if (ctx.inputs.size() != 4 || ctx.inputs[0].shape.size() != 2 ||
        ctx.inputs[1].shape.size() != 2 || ctx.inputs[2].shape.size() != 1 ||
        ctx.inputs[3].shape.size() != 1 ||
        ctx.inputs[0].dtype != DType::BF16 ||
        ctx.inputs[1].dtype != DType::I32 ||
        ctx.inputs[2].dtype != DType::I32 ||
        ctx.inputs[3].dtype != DType::I32) {
        throw std::runtime_error(
            "moe_init_routing_v3 expects BF16 x[N,H], I32 expertIdx[N,K], "
            "I32 expandedRowIdx[N*K], and I32 sort scratch");
    }

    // Build input shapes for DoTiling (only first 3 inputs: x, expertIdx, expertIdx)
    std::vector<::TileOps::MoeInitRoutingTensorShape> inputShapes;
    for (size_t i = 0; i < 4 && i < ctx.inputs.size(); i++) {
        ::TileOps::MoeInitRoutingTensorShape ts;
        ts.DimInfo = std::vector<int64_t>(ctx.inputs[i].shape.begin(), ctx.inputs[i].shape.end());
        inputShapes.push_back(ts);
    }

    // DoTiling expects 3 output shapes. Build them from input shapes:
    // Output 0: expandedX [n*k, cols], Output 1: expandedRowIdx [n*k], Output 2: expandedExpertIdx [n*k]
    int64_t n = ctx.inputs[1].shape[0];  // expertIdx rows
    int64_t k = ctx.inputs[1].shape[1];  // expertIdx cols (= topK)
    int64_t cols = ctx.inputs[0].shape[1];  // x cols (= hidden_size)
    int64_t totalLength = n * k;
    int64_t expertNum = ctx.attrs.get<int64_t>("num_experts", 0);
    // Ceil, not floor: this counts E8M0 *pairs* per row (the declared shape is
    // [nk, pairs, 2]), and the kernel's row width is 2*ceil(cols/64) bytes. A floor
    // here under-declares the row by 2 B for every cols that is not a multiple of 64.
    int64_t scaleCols = (cols + 63) / 64;
    const int64_t alignedRows = ((totalLength + 7) / 8) * 8;
    const int64_t alignedExperts = ((expertNum + 7) / 8) * 8;
    const int64_t minScratchElements =
        alignedRows * 2 + alignedExperts + 1;
    if (n <= 0 || k <= 0 || cols <= 0 || expertNum <= 0 ||
        expertNum > kMaxExperts || ctx.inputs[0].shape[0] != n ||
        ctx.inputs[2].shape[0] != totalLength ||
        ctx.inputs[3].shape[0] < minScratchElements) {
        throw std::runtime_error(
            "invalid shape or num_experts for moe_init_routing_v3");
    }
    std::vector<::TileOps::MoeInitRoutingTensorShape> outputShapes;
    ::TileOps::MoeInitRoutingTensorShape expandedXShape;
    expandedXShape.DimInfo = {totalLength, cols};
    outputShapes.push_back(expandedXShape);
    ::TileOps::MoeInitRoutingTensorShape expandedScaleShape;
    expandedScaleShape.DimInfo = {totalLength, scaleCols};
    outputShapes.push_back(expandedScaleShape);

    // active_rows: number of active tokens, derived from expertIdx.shape[0]
    int64_t activeRows = ctx.inputs[1].shape[0];
    // AIV lane count: resolved here because this is the only layer holding an
    // OpTilingContext. Same rule as abs / add / add_rms_norm / dynamic_mx_quant /
    // gather_v2, so this op's row partition stays consistent with its row-tiled
    // neighbours. `coreNum` inside the tiling data then drives BOTH the tile count
    // emitted below and the kernel-side perCoreRow_, so there is a single source of
    // truth. Never fall back to a literal: `aivNum = 8` was a hang-fix regression.
    const auto laneCount = ctx.attrs.get<int64_t>("lane_count", 0);
    const uint32_t aivLanes =
        ::blade::rowTileLanes(laneCount, laneCount > 0 ? 0 : ::blade::get_core_num(::blade::CoreType::AIV));
    ::TileOps::MoeInitRoutingV3TilingData fullTiling;
    ::TileOps::MoeInitRoutingTilingBase tilingBase;
    if (tilingBase.DoTiling(&fullTiling, "moe_init_routing_v3",
            expertNum, static_cast<size_t>(activeRows), inputShapes,
            outputShapes, aivLanes) != ::TileOps::TilingStatus::TILING_SUCCESS) {
        throw std::runtime_error("moe_init_routing_v3 tiling failed");
    }

    CopyTilingFromTileOps(fullTiling, tilingData);

    // Return a single TileSize for the 1 declared output (expandedX).
    // The kernel uses tileIdx/tileNum for multi-core parallelism internally.
    // We need tCnt = coreNum so enough AICore tiles are dispatched.
    // Split the output M dimension into coreNum stripes to create coreNum tiles.
    int64_t activeCoreNum = tilingData.gatherOutComputeParamsOp.needCoreNum;
        
    if (activeCoreNum <= 0) activeCoreNum = 1;
    int64_t perCoreM = (totalLength + activeCoreNum - 1) / activeCoreNum;

    std::vector<blade::TileSize> tiles;
    for (int64_t i = 0; i < activeCoreNum; i++) {
        tiles.push_back(blade::TileSize{"expandedX", std::vector<int64_t>{perCoreM, cols}});
        tiles.push_back(blade::TileSize{"expandedScale", std::vector<int64_t>{perCoreM, scaleCols, 2}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_init_routing_v3,
    mk::operators::MoeInitRoutingV3OpArgs,
    mk::operators::defineMoeInitRoutingV3Schema,
    mk::operators::MoeInitRoutingV3TilingFunc,
    {
        "moe_init_routing_v3", "moe_init_routing_v3", "./operators/moe_init_routing_v3/kernel/moe_init_routing_v3.cpp", blade::TileOpTypeVector,
    }
);
