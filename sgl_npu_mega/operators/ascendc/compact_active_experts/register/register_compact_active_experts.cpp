#include "register_compact_active_experts.h"

#include "op_host/compact_active_experts_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineCompactActiveExpertsSchema() {
    using namespace blade;
    auto op = schemaBuilder("compact_active_experts")
        .inputs("expertCounts")
        .outputs("activeExperts");

    // Layout: activeExperts[0] is activeCount; activeExperts[1..activeCount]
    // are expert ids. The fixed-capacity output keeps graph shapes static.
    op.output("activeExperts")
        .shape({dim("expertCounts", 0) + cst(1)})
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);

    op.outputTile("activeExperts")
        .tileDims("e")
        .reads("expertCounts", {axismap::all()});
    return op;
}

std::vector<blade::TileSize> CompactActiveExpertsTilingFunc(
    const OpTilingContext &ctx,
    CompactActiveExpertsTilingData &tilingData) {
    tilingData.numExperts = static_cast<uint32_t>(ctx.inputs[0].shape[0]);
    tilingData.dtypeSize = ctx.inputs[0].dtype == DType::I64 ? 8U : 4U;
    return {TileSize{
        "activeExperts",
        std::vector<int64_t>{static_cast<int64_t>(tilingData.numExperts + 1)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(compact_active_experts,
    mk::operators::CompactActiveExpertsTilingData,
    mk::operators::defineCompactActiveExpertsSchema,
    mk::operators::CompactActiveExpertsTilingFunc,
    {
        "compact_active_experts",
        "compact_active_experts",
        "./operators/compact_active_experts/op_kernel/compact_active_experts.cpp",
        blade::TileOpTypeVector,
    });
