#include "register_moe_finalize_routing_v2.h"
#include "op_host/moe_finalize_routing_v2_tiling.h"
#include "blade.h"
#include "tiling/hardware_cores.h"
#include "tiling/row_tile.h"
#include <acl/acl.h>
#include <stdexcept>
#include <string>

namespace mk::operators {

namespace TileOpsHelper {

static inline ::TileOps::DataType ConvertDType(DType dtype) {
    switch (dtype) {
        case DType::FP16:
            return ::TileOps::DataType::FLOAT16;
        case DType::BF16:
            return ::TileOps::DataType::BF16;
        case DType::F32:
            return ::TileOps::DataType::FLOAT;
        default:
            return ::TileOps::DataType::BF16;
    }
}

} // namespace TileOpsHelper

mk::SchemaBuilder defineMoeFinalizeRoutingV2Schema() {
    using namespace mk;
    auto op = schemaBuilder("moe_finalize_routing_v2")
        .inputs("expanded_x", "expanded_row_idx", "skip1", "skip2", "bias", "scales", "expert_idx", "userWS")
        .outputs("y");
    // Output shape: [N, H] where N = numTokens, H = hiddenSize (last dim of expanded_x)
    // N comes from skip1.shape[0] (always provided in all current use cases)
    op.output("y").like(op.input("expanded_x"))
#ifdef ENABLE_PLATFORM_A3
        .shape({dim("skip1", 0), dim("expanded_x", 2)});
#else
        .shape({dim("skip1", 0), dim("expanded_x", 1)});
#endif
    op.outputTile("y")
        .tileDims("m", "n")
#ifdef ENABLE_PLATFORM_A3
        .reads("expanded_x", {axismap::all(), axismap::all(), axismap::all()})
#else
        .reads("expanded_x", {axismap::all(), axismap::all()})
#endif
        .reads("expanded_row_idx", {axismap::all()})
        .reads("skip1", {axismap::all(), axismap::all()})
        .reads("skip2", {axismap::all(), axismap::all()})
        .reads("bias", {axismap::all(), axismap::all()})
#ifdef ENABLE_PLATFORM_A3
        .reads("scales", {axismap::all()})
#else
        .reads("scales", {axismap::all(), axismap::all()})
#endif
        .reads("expert_idx", {axismap::all(), axismap::all()})
        .reads("userWS", {axismap::all()});
    op.skipPreDispatch();
    op.inlineSync();
    return op;
}

std::vector<mk::TileSize> MoeFinalizeRoutingV2TilingFunc(
    const OpTilingContext &ctx,
    MoeFinalizeRoutingV2OpArgs &tilingData)
{
    const auto &expandedXShape = ctx.inputs[0].shape;
    const auto &expandedRowIdxShape = ctx.inputs[1].shape;
    const auto &scalesShape = ctx.inputs[5].shape;
    const auto &expertIdxShape = ctx.inputs[6].shape;

    // scales may be 1D [N*K] or 2D [N, K]; tiling expects 2D [N, K]
    // For 1D, infer K = N*K / N, where N comes from skip1 shape or output shape
    int64_t totalNK = scalesShape.size() > 0 ? scalesShape[0] : 1; // N*K
    int64_t nTokens = ctx.outputs[0].shape.size() > 0 ? ctx.outputs[0].shape[0] : 1; // N from output
    int scalesShapeM = nTokens;  // N
    int scalesShapeN = totalNK / nTokens;  // K = N*K / N
    if (scalesShape.size() > 1) {
        scalesShapeM = static_cast<int>(scalesShape[0]);
        scalesShapeN = static_cast<int>(scalesShape[1]);
    }

    // expanded_x may be 3D [E, N*K, H] (from GMM output) or 2D [N*K, H].
    // Tiling engine expects 2D [N*K, H]. Strip first dim if 3D.
    std::vector<uint64_t> expandedXShapeForTiling;
    if (expandedXShape.size() >= 3) {
        // 3D: strip expert dim, keep [N*K, H]
        expandedXShapeForTiling.assign(expandedXShape.begin() + 1, expandedXShape.end());
    } else {
        // 2D: use as-is
        expandedXShapeForTiling.assign(expandedXShape.begin(), expandedXShape.end());
    }
    if (expandedRowIdxShape.size() > 0 && expandedXShapeForTiling.size() > 0 &&
        expandedXShapeForTiling[0] != expandedRowIdxShape[0]) {
        expandedXShapeForTiling[0] = expandedRowIdxShape[0];
    }

    ::TileOps::MoeFinalizeRoutingV2InputShapes inputShapes;
    inputShapes.expandedXShape = {expandedXShapeForTiling.begin(), expandedXShapeForTiling.end()};
    inputShapes.expandedRowIdxShape = {expandedRowIdxShape.begin(), expandedRowIdxShape.end()};
    // scales: always pass 2D [N, K] to tiling engine
    inputShapes.scalesOptionalShape.clear();
    inputShapes.scalesOptionalShape.push_back(scalesShapeM);
    inputShapes.scalesOptionalShape.push_back(scalesShapeN);
    inputShapes.dropPadModeOptional = 0;

    if (ctx.inputs.size() > 2 && ctx.inputs[2].shape.size() > 0 && ctx.inputs[2].shape[0] > 0)
        inputShapes.x1OptionalShape = {ctx.inputs[2].shape.begin(), ctx.inputs[2].shape.end()};

    // skip2 and bias: use attrs to control whether they are null, regardless of shape.
    // This allows us to provide valid 2D shapes (to satisfy framework reads() validation)
    // while still telling the kernel these inputs are null.
    int64_t skip2IsNull = ctx.attrs.get<int64_t>("skip2_is_null", 1);
    int64_t biasIsNull = ctx.attrs.get<int64_t>("bias_is_null", 1);

    if (skip2IsNull == 0 && ctx.inputs.size() > 3 && ctx.inputs[3].shape.size() > 0 && ctx.inputs[3].shape[0] > 0)
        inputShapes.x2OptionalShape = {ctx.inputs[3].shape.begin(), ctx.inputs[3].shape.end()};
    if (biasIsNull == 0 && ctx.inputs.size() > 4 && ctx.inputs[4].shape.size() > 0 && ctx.inputs[4].shape[0] > 0)
        inputShapes.biasOptionalShape = {ctx.inputs[4].shape.begin(), ctx.inputs[4].shape.end()};

    // expertForSourceRow is only used for bias row indexing (ISBIASEXIST=true path).
    // When bias_is_null=1, we must NOT set expertIdxOptionalShape — otherwise the
    // tiling algorithm produces a WITH_BIAS tilingKey (e.g. 20003) and the kernel
    // tries to read bias/expertForSourceRow from garbage buffers.
    // expert_idx may be 1D [N*K] or 2D [N, K]; tiling expects 2D [N, K].
    if (biasIsNull == 0 && ctx.inputs.size() > 6 && ctx.inputs[6].shape.size() > 0 && ctx.inputs[6].shape[0] > 0) {
        inputShapes.expertIdxOptionalShape.clear();
        inputShapes.expertIdxOptionalShape.push_back(scalesShapeM);
        inputShapes.expertIdxOptionalShape.push_back(scalesShapeN);
    }

    const auto &outputShape = ctx.outputs[0].shape;
    inputShapes.outShape = {outputShape.begin(), outputShape.end()};

    ::TileOps::DataType dataType = TileOpsHelper::ConvertDType(ctx.inputs[0].dtype);
    // Lane count through the shared interface (tiling/row_tile.h): the graph may
    // pin "lane_count", otherwise the device AIV width (A5: 32 AIC x 2 = 64) and
    // finally the platform default.  Every row-tiled Vector op resolves it the
    // same way, so this op cuts the token axis exactly like its neighbours.
    const int64_t tileNums = static_cast<int64_t>(
        ::mk::rowTileLanes(ctx.attrs.get<int64_t>("lane_count", 0), ::mk::hardwareAivLanes()));
    int64_t ubSize = 16 * 1024;

    ::TileOps::MoeFinalizeRoutingV2TilingData fullTiling;
    auto status = ::TileOps::Tiling4MoeFinalizeRoutingV2(inputShapes, fullTiling, tileNums, ubSize, dataType);

    if (status != ::TileOps::GraphStatus::GRAPH_SUCCESS) {
        return {};
    }

    // Copy numeric fields to trivially-copyable struct
    tilingData.totalCoreNum = fullTiling.totalCoreNum;
    tilingData.usedCoreNum = fullTiling.usedCoreNum;
    tilingData.skip2IsNull = fullTiling.skip2IsNull;
    tilingData.biasRowNum = fullTiling.biasRowNum;
    tilingData.totalRowNum = fullTiling.totalRowNum;
    tilingData.H = fullTiling.H;
    tilingData.normalH = fullTiling.normalH;
    tilingData.unnormalH = fullTiling.unnormalH;
    tilingData.hSliceNum = fullTiling.hSliceNum;
    tilingData.normalK = fullTiling.normalK;
    tilingData.unnormalK = fullTiling.unnormalK;
    tilingData.kSliceNum = fullTiling.kSliceNum;
    tilingData.K = fullTiling.K;
    tilingData.normalCoreHandleNum = fullTiling.normalCoreHandleNum;
    tilingData.normalCoreLoopNum = fullTiling.normalCoreLoopNum;
    tilingData.normalCoreHandleNumPerLoop = fullTiling.normalCoreHandleNumPerLoop;
    tilingData.normalCoreHandleNumTailLoop = fullTiling.normalCoreHandleNumTailLoop;
    tilingData.tailCoreHandleNum = fullTiling.tailCoreHandleNum;
    tilingData.tailCoreLoopNum = fullTiling.tailCoreLoopNum;
    tilingData.tailCoreHandleNumPerLoop = fullTiling.tailCoreHandleNumPerLoop;
    tilingData.tailCoreHandleNumTailLoop = fullTiling.tailCoreHandleNumTailLoop;
    tilingData.tilingKey = fullTiling.tilingKey;
    tilingData.skip1IsNull = fullTiling.skip1IsNull;
    tilingData.dropPadMode = fullTiling.dropPadMode;
    tilingData.scalesIsNull = fullTiling.scalesIsNull;
    tilingData.workSpaceSize = fullTiling.workSpaceSize;
    tilingData.nHParallelMode = fullTiling.nHParallelMode;
    tilingData.scalesDataType = static_cast<int64_t>(TileOpsHelper::ConvertDType(ctx.inputs[5].dtype));
    tilingData.roundRoutedBeforeSkip = ctx.attrs.get<int64_t>("round_routed_before_skip", 0);
    if (tilingData.roundRoutedBeforeSkip &&
        (tilingData.tilingKey != 20033 || ctx.inputs[0].dtype != DType::BF16)) {
        throw std::runtime_error("round_routed_before_skip requires BF16 no-bias CutH (tiling key 20033)");
    }

    const int64_t hiddenDim = ctx.outputs[0].shape.size() > 1 ? ctx.outputs[0].shape[1] : 1;
    const int64_t tokenNum = ctx.outputs[0].shape.empty() ? 1 : ctx.outputs[0].shape[0];
    const int64_t coreNum = fullTiling.usedCoreNum;
    if (fullTiling.nHParallelMode != 0) {
        // Multiple cores write disjoint H slices of the same physical token
        // rows.  A per-token regular tile would create only N tasks (N < lanes
        // on this path) and defeat N x H parallelism, so repeat the full output
        // tile once per scheduled core.  Dependencies remain conservative:
        // downstream consumers wait for every repeated producer tile.
        // repeat == coreNum <= tileNums, so the tile count stays within the
        // device lane count.
        return {mk::repeatedTile("y", {tokenNum, hiddenDim}, coreNum)};
    }

    // One tile per working core.  The tiling gives each core
    // `normalCoreHandleNum` token rows and the last one `tailCoreHandleNum`
    // (normalCoreLoopNum/tailCoreLoopNum follow it); a regular partition of the
    // same row block clamps its final tile to exactly that remainder, so tile i
    // now writes precisely the rows it is declared to write.
    //
    // Before this, every core was declared as a single row while the kernel
    // walked `normalCoreHandleNum` rows.  That registered ceil(M / 1) tiles for a
    // device with only `tileNums` lanes -- e.g. 128 tiles on 64 A5 lane for
    // BS16/MTP8 -- so half of them dispatched only to return immediately, and
    // worse, a consumer's dependency edge for an odd row pointed at one of those
    // no-op tiles instead of at the core that actually wrote the row (exactly the
    // producer-tile-i / consumer-tile-i mismatch row_tile.h exists to prevent).
    // Tile count is now ceil(M / normalCoreHandleNum) == usedCoreNum <= tileNums.
    if (coreNum <= 0 || fullTiling.normalCoreHandleNum <= 0) {
        return {mk::TileSize{"y", std::vector<int64_t>{tokenNum, hiddenDim}}};
    }
    const int64_t blockRows = static_cast<int64_t>(::mk::rowTileRows(
        static_cast<uint64_t>(tokenNum), static_cast<uint32_t>(tileNums)));
    if (blockRows != fullTiling.normalCoreHandleNum) {
        throw std::runtime_error(
            "moe_finalize_routing_v2: tiling row split (" +
            std::to_string(fullTiling.normalCoreHandleNum) +
            ") disagrees with the shared row partition (" + std::to_string(blockRows) +
            ") for M=" + std::to_string(tokenNum) + ", lanes=" + std::to_string(tileNums));
    }
    return {mk::TileSize{"y", std::vector<int64_t>{fullTiling.normalCoreHandleNum, hiddenDim}}};
}

} // namespace mk::operators

MK_DEFINE_OP(moe_finalize_routing_v2,
    mk::operators::MoeFinalizeRoutingV2OpArgs,
    mk::operators::defineMoeFinalizeRoutingV2Schema,
    mk::operators::MoeFinalizeRoutingV2TilingFunc,
    {
        "moe_finalize_routing_v2", "moe_finalize_routing_v2", "./operators/moe_finalize_routing_v2/kernel/moe_finalize_routing_v2.cpp", mk::TileOpTypeVector,
    }
);
