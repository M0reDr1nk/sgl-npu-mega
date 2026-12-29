#include "register_moe_init_routing.h"
#include "op_host/moe_init_routing_tiling.h"
#include "blade.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineMoeInitRoutingSchema() {
    using namespace blade;
    // Inputs: MX-quantized activations x[rows, width] (FP8_E4M3), their E8M0
    // scales scale[rows, width/64, 2] (U8) and expert_ids[rows, topk] (I32).
    // Outputs: expert-sorted activations/scales, the token-major inverse map
    // and per-expert token counts.
    auto op = schemaBuilder("moe_init_routing")
        .inputs("x", "scale", "expert_ids")
        .outputs("expanded_x", "expanded_scale", "expanded_row_idx", "expert_counts");

    const auto routes = dim("expert_ids", 0) * dim("expert_ids", 1);

    op.output("expanded_x")
        .like(op.input("x"))
        .shape({routes, dim("x", 1)})
        .dtype(DType::FP8_E4M3)
        .poolHint(MemoryPool::Recyclable);
    op.output("expanded_scale")
        .like(op.input("scale"))
        .shape({routes, dim("scale", 1), dim("scale", 2)})
        .dtype(DType::U8)
        .poolHint(MemoryPool::Recyclable);
    op.output("expanded_row_idx")
        .shape({routes})
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);
    op.output("expert_counts")
        .shape({attr("num_experts")})
        .dtype(DType::I64)
        .poolHint(MemoryPool::Recyclable);

    // The kernel scatters by expert id, so every route tile reads the full
    // expert id map; activation and scale reads stay conservative as well.
    op.outputTile("expanded_x")
        .tileDims("m", "n")
        .reads("x", {axismap::all(), axismap::all()})
        .reads("scale", {axismap::all(), axismap::all(), axismap::all()})
        .reads("expert_ids", {axismap::all(), axismap::all()});
    op.outputTile("expanded_scale")
        .tileDims("m", "n", "pair")
        .reads("scale", {axismap::all(), axismap::all(), axismap::all()})
        .reads("expert_ids", {axismap::all(), axismap::all()});
    op.outputTile("expanded_row_idx")
        .tileDims("m")
        .reads("expert_ids", {axismap::all(), axismap::all()});
    op.outputTile("expert_counts")
        .tileDims("e")
        .reads("expert_ids", {axismap::all(), axismap::all()});

    return op;
}

static int64_t AttrInt64(const OpAttributes &attrs, const char *name, int64_t fallback) {
    return attrs.get<int64_t>(name, fallback);
}

std::vector<blade::TileSize> MoeInitRoutingTilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingTilingData &tilingData) {
    if (ctx.inputs.size() < 3) {
        throw std::runtime_error("moe_init_routing expects x, scale and expert_ids inputs");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &scaleShape = ctx.inputs[1].shape;
    const auto &idsShape = ctx.inputs[2].shape;
    if (xShape.size() != 2 || idsShape.size() != 2 || scaleShape.size() != 3) {
        throw std::runtime_error(
            "moe_init_routing expects x[rows,width], scale[rows,width/64,2], "
            "expert_ids[rows,topk]");
    }

    const int64_t rows = idsShape[0];
    const int64_t width = xShape[1];
    const int64_t topk = idsShape[1];
    const int64_t experts = AttrInt64(ctx.attrs, "num_experts", 0);
    const int64_t routes = rows * topk;
    const int64_t scaleDim1 = scaleShape[1];
    const int64_t scaleDim2 = scaleShape[2];

    if (rows <= 0 || width <= 0 || topk <= 0 || experts <= 0) {
        throw std::runtime_error("moe_init_routing requires positive rows/width/topk/experts");
    }
    // A shared row writes one aligned inverse-map segment of eight int32 indices.
    const bool alignedRow = topk == static_cast<int64_t>(kMoeInitRoutingDmaAlign / sizeof(int32_t));
    const bool shareRows = alignedRow && AttrInt64(ctx.attrs, "share_rows", 0) == 1;
    if (shareRows) {
        if (routes > static_cast<int64_t>(kMoeInitRoutingMaxRoutes)) {
            throw std::runtime_error("moe_init_routing route count exceeds the direct-routing window");
        }
        // Keys, ranks, two aligned histograms, counts and two activation/scale slots.
        constexpr int64_t budget = 240 * 1024;
        if (width > budget || experts > budget ||
            8 * routes + 2 * ((4 * experts + 31) & ~31LL) + 8 * experts +
                2 * (width + width / kMoeInitRoutingScaleBlock) > budget) {
            throw std::runtime_error("moe_init_routing exceeds the vector UB budget");
        }
    } else {
        if (routes > static_cast<int64_t>(kMoeInitRoutingLegacyMaxRoutes)) {
            throw std::runtime_error("moe_init_routing route count exceeds the direct-routing window");
        }
    }
    if (routes % 8 != 0) {
        throw std::runtime_error("moe_init_routing requires 32-byte aligned expert id copies");
    }
    if (width % 1024 != 0) {
        throw std::runtime_error("moe_init_routing requires width to be a multiple of 1024");
    }
    if (experts % static_cast<int64_t>(kMoeInitRoutingGroupTile) != 0) {
        throw std::runtime_error("moe_init_routing requires experts to be a multiple of 4");
    }
    if (scaleDim1 * scaleDim2 != width / static_cast<int64_t>(kMoeInitRoutingScaleBlock)) {
        throw std::runtime_error("moe_init_routing scale bytes do not match the activation width");
    }
    if (xShape[0] != rows || scaleShape[0] != rows) {
        throw std::runtime_error("moe_init_routing inputs must share the same row count");
    }

    int64_t blocks = AttrInt64(ctx.attrs, "blocks", 1);
    if (blocks <= 0) {
        blocks = 1;
    }
    if (shareRows) {
        blocks = blocks > 72 ? 72 : blocks;
    } else {
        blocks = blocks > 64 ? 64 : blocks;
    }

    tilingData.rows = static_cast<uint32_t>(rows);
    tilingData.width = static_cast<uint32_t>(width);
    tilingData.topk = static_cast<uint32_t>(topk);
    tilingData.experts = static_cast<uint32_t>(experts);
    tilingData.routes = static_cast<uint32_t>(routes);
    tilingData.blocks = static_cast<uint32_t>(blocks);
    tilingData.scaleBytes = static_cast<uint32_t>(width / kMoeInitRoutingScaleBlock);
    tilingData.groupTile = kMoeInitRoutingGroupTile;
    tilingData.shareRows = shareRows ? 1U : 0U;

    // Each AIV lane receives the same full-output tile and strides by blockIdx,
    // matching the repeated-tile layout used by captured native children.
    std::vector<blade::TileSize> tiles;
    tiles.push_back(blade::repeatedTile(
        "expanded_x", {routes, width}, blocks));
    tiles.push_back(blade::repeatedTile(
        "expanded_scale", {routes, scaleDim1, scaleDim2}, blocks));
    tiles.push_back(blade::repeatedTile(
        "expanded_row_idx", {routes}, blocks));
    tiles.push_back(blade::repeatedTile(
        "expert_counts", {experts}, blocks));
    return tiles;
}

}  // namespace mk::operators

MK_DEFINE_OP(moe_init_routing,
    mk::operators::MoeInitRoutingTilingData,
    mk::operators::defineMoeInitRoutingSchema,
    mk::operators::MoeInitRoutingTilingFunc,
    {
        "moe_init_routing",
        "moe_init_routing",
        "./operators/moe_init_routing/op_kernel/moe_init_routing.cpp",
        blade::TileOpTypeVector,
    });
