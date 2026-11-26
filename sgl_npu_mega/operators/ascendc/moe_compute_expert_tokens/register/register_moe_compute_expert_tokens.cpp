#include "register_moe_compute_expert_tokens.h"
#include "op_host/moe_compute_expert_tokens_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeComputeExpertTokensSchema() {
    using namespace blade;
    // ios layout: [0]=sortedExperts (input), [1]=out (output), [2]=workspace (scratch)
    // Adding workspace as schema output so bindOpHandles fills io[2] with Managed buffer.
    // Co-produced with "out" — same tile partition.
    auto op = schemaBuilder("moe_compute_expert_tokens")
        .inputs("sortedExperts", "numExpert", "workspace")
        .outputs("out");
    op.output("out").like(op.input("sortedExperts")).shape({dim("numExpert", 0)});
    op.outputTile("out")
        .tileDims("m")
        .reads("sortedExperts", {axismap::all()});
    return op;
}

std::vector<blade::TileSize> MoeComputeExpertTokensTilingFunc(
    const OpTilingContext &ctx,
    MoeComputeExpertTokensOpArgs &opArgs) {

    const auto &inputShape = ctx.inputs[0].shape;
    int32_t numOfExpert = ctx.outputs[0].shape[0];
    uint32_t tileCount = 24;

    std::vector<int64_t> inShape(inputShape.begin(), inputShape.end());

    TileOps::MoeComputeExpertTokensTilingData fullTiling;
    uint32_t ret = TileOps::Tiling4MoeComputeExpertTokens(inShape, numOfExpert, fullTiling, tileCount);

    if (ret != 0) {
        return {blade::TileSize{"out", std::vector<int64_t>{256}}};
    }
    opArgs.tilingData = fullTiling;

    // The kernel partitions the INPUT (sortedExpertNum) using tileIdx as a core
    // index. We must create at least usedCoreNumBefore tiles so every input
    // chunk gets processed. Since the kernel writes to the same output buffer
    // from all tiles (via atomic_max for SS, or via workspace+WholeReduceMax
    // for M/L), the correct tile partition is to give all tiles the full
    // output range.  We use RepeatedTile: one physical tile covering the
    // entire output, repeated usedCoreNumBefore times.
    int64_t coreNum = fullTiling.usedCoreNumBefore;
    return {blade::repeatedTile("out", {static_cast<int64_t>(numOfExpert)}, coreNum)};
}

} // namespace mk::operators

MK_DEFINE_OP(moe_compute_expert_tokens,
    mk::operators::MoeComputeExpertTokensOpArgs,
    mk::operators::defineMoeComputeExpertTokensSchema,
    mk::operators::MoeComputeExpertTokensTilingFunc,
    {
        "moe_compute_expert_tokens", "moe_compute_expert_tokens", "./operators/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp", blade::TileOpTypeVector,
    }
);
