#include "logger.h"
#include "register_moe_token_unpermute.h"
#include "op_host/moe_token_unpermute_tiling.h"
#include "blade.h"

// Platform config macros - these are platform-dependent values that cannot be
// easily obtained from the megakernel framework at register time.
// The user will replace these with actual platform info propagation later.
#ifndef MOE_TOKEN_UNPERMUTE_MAX_CORE_NUM
#define MOE_TOKEN_UNPERMUTE_MAX_CORE_NUM 24
#endif

#ifndef MOE_TOKEN_UNPERMUTE_UB_SIZE
#define MOE_TOKEN_UNPERMUTE_UB_SIZE (192 * 1024)
#endif

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeTokenUnpermuteSchema() {
    using namespace blade;
    // 3 inputs: permuted_tokens (2D), sorted_indices (1D), probs (2D, optional via attr)
    // 1 output: unpermuted_tokens (2D)
    // Output shape: [tokens_num, hidden_size]
    //   tokens_num comes from probs dim(0) (probs is always provided as a tensor;
    //   when probs_is_null=1 attr is set, the kernel ignores probs data but the
    //   shape is still used for inference).
    //   hidden_size comes from permuted_tokens dim(1).
    auto op = schemaBuilder("moe_token_unpermute")
        .inputs("permutedTokens", "sortedIndices", "probsOptional")
        .outputs("out");
    op.output("out").like(op.input("permutedTokens"))
        .shape({dim("probsOptional", 0), dim("permutedTokens", 1)});

    // Use conservative (all) read dependencies - the kernel accesses permutedTokens
    // via data-dependent sortedIndices, so precise tile-level deps are not expressible.
    op.outputTile("out")
        .tileDims("m", "n")
        .reads("permutedTokens", {axismap::all(), axismap::all()})
        .reads("sortedIndices", {axismap::all()})
        .reads("probsOptional", {axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> MoeTokenUnpermuteTilingFunc(
    const OpTilingContext &ctx,
    MoeTokenUnpermuteOpArgs &tilingData)
{
    // Extract input shapes from context
    const auto &permutedTokensShape = ctx.inputs[0].shape;
    const auto &sortedIndicesShape = ctx.inputs[1].shape;
    const auto &probsShape = ctx.inputs[2].shape;

    // Read attrs: top_k and probs_is_null
    // top_k: -1 means not provided (will be inferred from probs shape or default to 1)
    // probs_is_null: 0 means probs is present, 1 means probs is null (kernel ignores it)
    int64_t topK = ctx.attrs.get<int64_t>("top_k", -1);
    int64_t probsIsNull = ctx.attrs.get<int64_t>("probs_is_null", 0);

    // Build input shapes for tiling
    ::TileOps::MoeTokenUnpermuteInputShapes inputShapes;
    inputShapes.tokensShape = {static_cast<int>(permutedTokensShape[0]),
                               static_cast<int>(permutedTokensShape[1])};
    inputShapes.sortedIndicesShape = {static_cast<int>(sortedIndicesShape[0])};
    if (probsIsNull == 0 && probsShape.size() >= 2) {
        inputShapes.probsShape = {static_cast<int>(probsShape[0]),
                                  static_cast<int>(probsShape[1])};
    }
    // outShape: [tokens_num, hidden_size]
    inputShapes.outShape = {static_cast<int>(ctx.outputs[0].shape[0]),
                            static_cast<int>(ctx.outputs[0].shape[1])};

    // Build input dtypes for tiling — ctx.inputs[i].dtype is already blade::DType,
    // which is what the op_host tiling expects.  No conversion needed.
    ::TileOps::MoeTokenUnpermuteInputDtypes dtypes;
    dtypes.tokensDtype = ctx.inputs[0].dtype;
    dtypes.sortedIndicesDtype = blade::DType::I32;
    if (probsIsNull == 0 && ctx.inputs.size() > 2) {
        dtypes.probsDtype = ctx.inputs[2].dtype;
    } else {
        dtypes.probsDtype = dtypes.tokensDtype;
    }

    // Call op_host tiling implementation
    ::TileOps::MoeTokenUnpermuteTilingData fullTiling;
    auto status = ::TileOps::Tiling4MoeTokenUnpermute(
        inputShapes, dtypes, fullTiling,
        MOE_TOKEN_UNPERMUTE_MAX_CORE_NUM,
        MOE_TOKEN_UNPERMUTE_UB_SIZE,
        topK);

    if (status != ::TileOps::GraphStatus::GRAPH_SUCCESS) {
        mk_err("Call Tiling4MoeTokenUnpermute fail:%d", status);
        return {};
    }

    // Copy tiling fields to trivially-copyable OpArgs struct
    tilingData.hidden_size = fullTiling.hidden_size;
    tilingData.top_k = fullTiling.top_k;
    tilingData.num_out_tokens = fullTiling.num_out_tokens;
    tilingData.hidden_splited_length = fullTiling.hidden_splited_length;
    tilingData.hidden_splited_num = fullTiling.hidden_splited_num;
    tilingData.hidden_splited_remain = fullTiling.hidden_splited_remain;
    tilingData.tokens_core_length = fullTiling.tokens_core_length;
    tilingData.tokens_core_remain = fullTiling.tokens_core_remain;
    tilingData.tokens_splited_length = fullTiling.tokens_splited_length;
    tilingData.tokens_splited_num = fullTiling.tokens_splited_num;
    tilingData.tokens_splited_remain = fullTiling.tokens_splited_remain;
    tilingData.buffer_num = fullTiling.buffer_num;
    tilingData.usedCoreNum = fullTiling.usedCoreNum;
    tilingData.tilingKey = fullTiling.tilingKey;
    tilingData.workSpaceSize = fullTiling.workSpaceSize;

    // Build tile sizes: one tile per core, each producing 1 row of output
    int64_t hiddenDim = ctx.outputs[0].shape.size() > 1
                            ? static_cast<int64_t>(ctx.outputs[0].shape[1])
                            : 1;
    int64_t coreNum = fullTiling.usedCoreNum;
    std::vector<blade::TileSize> tiles;

    for (int64_t i = 0; i < coreNum; i++) {
        tiles.push_back(blade::TileSize{"out", std::vector<int64_t>{1, hiddenDim}});
    }
    return tiles;
}

} // namespace mk::operators

MK_DEFINE_OP(moe_token_unpermute,
    mk::operators::MoeTokenUnpermuteOpArgs,
    mk::operators::defineMoeTokenUnpermuteSchema,
    mk::operators::MoeTokenUnpermuteTilingFunc,
    {
        "moe_token_unpermute", "moe_token_unpermute",
        "./operators/moe_token_unpermute/op_kernel/moe_token_unpermute.cpp",
        blade::TileOpTypeVector,
    }
);
