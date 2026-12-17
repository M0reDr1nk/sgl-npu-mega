#include "register_pack_scatter_dsa_c8_kv.h"
#include "op_host/pack_scatter_dsa_c8_kv_tiling.h"
#include "blade.h"

#include <stdexcept>
#include <vector>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder definePackScatterDsaC8KvSchema() {
    auto op = schemaBuilder("pack_scatter_dsa_c8_kv")
        .inputs("latent", "rope", "scale", "slot_mapping", "kv_cache_in")
        .outputs("kv_cache_out");

    const auto recordBytes = dim("latent", 1) + dim("rope", 1) + dim("scale", 1);
    op.output("kv_cache_out")
        .shape({attr("num_slots"), recordBytes})
        .dtype(DType::U8)
        .poolHint(MemoryPool::External);

    op.outputTile("kv_cache_out")
        .tileDims("s", "b")
        .reads("latent", {axismap::all(), axismap::all()})
        .reads("rope", {axismap::all(), axismap::all()})
        .reads("scale", {axismap::all(), axismap::all()})
        .reads("slot_mapping", {axismap::all()})
        .reads("kv_cache_in", {axismap::all(), axismap::all()});

    return op;
}

std::vector<blade::TileSize> PackScatterDsaC8KvTilingFunc(
    const OpTilingContext &ctx,
    PackScatterDsaC8KvTilingData &tilingData) {
    if (ctx.inputs.size() < 5) {
        throw std::runtime_error(
            "pack_scatter_dsa_c8_kv expects latent, rope, scale, slot_mapping, kv_cache_in");
    }
    const auto &latentShape = ctx.inputs[0].shape;
    const auto &ropeShape = ctx.inputs[1].shape;
    const auto &scaleShape = ctx.inputs[2].shape;
    const auto &slotShape = ctx.inputs[3].shape;
    const auto &kvCacheShape = ctx.inputs[4].shape;
    if (latentShape.size() != 2 || ropeShape.size() != 2 || scaleShape.size() != 2 ||
        slotShape.size() != 1 || kvCacheShape.size() != 2) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv input ranks mismatch");
    }
    const int64_t rows = latentShape[0];
    const int64_t latentBytes = latentShape[1];
    const int64_t ropeBytes = ropeShape[1];
    const int64_t scaleBytes = scaleShape[1];
    const int64_t recordBytes = latentBytes + ropeBytes + scaleBytes;
    const int64_t numSlots = ctx.attrs.get<int64_t>("num_slots", 0);

    if (rows <= 0 || rows > static_cast<int64_t>(kPackScatterDsaC8MaxRows)) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv rows out of supported window");
    }
    if (ropeShape[0] != rows || scaleShape[0] != rows || slotShape[0] != rows) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv row counts must match");
    }
    if (numSlots <= 0) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv num_slots must be positive");
    }
    if (latentBytes % static_cast<int64_t>(kPackScatterDsaC8DmaAlign) != 0 ||
        ropeBytes % static_cast<int64_t>(kPackScatterDsaC8DmaAlign) != 0) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv latent/rope bytes must be 32B aligned");
    }

    const bool slotIsI64 = (ctx.inputs[3].dtype == DType::I64);
    if (!slotIsI64 && ctx.inputs[3].dtype != DType::I32) {
        throw std::runtime_error("pack_scatter_dsa_c8_kv slot_mapping must be I32 or I64");
    }

    int64_t blocks = ctx.attrs.get<int64_t>("blocks", rows);
    if (blocks <= 0) {
        blocks = 1;
    }
    if (blocks > rows) {
        blocks = rows;
    }
    if (blocks > 72) {
        blocks = 72;
    }

    tilingData.rows = static_cast<uint32_t>(rows);
    tilingData.numSlots = static_cast<uint32_t>(numSlots);
    tilingData.latentBytes = static_cast<uint32_t>(latentBytes);
    tilingData.ropeBytes = static_cast<uint32_t>(ropeBytes);
    tilingData.scaleBytes = static_cast<uint32_t>(scaleBytes);
    tilingData.recordBytes = static_cast<uint32_t>(recordBytes);
    tilingData.slotIsI64 = slotIsI64 ? 1u : 0u;
    tilingData.blocks = static_cast<uint32_t>(blocks);

    std::vector<blade::TileSize> tiles;
    tiles.push_back(blade::repeatedTile("kv_cache_out", {numSlots, recordBytes}, blocks));
    return tiles;
}

}  // namespace mk::operators

MK_DEFINE_OP(pack_scatter_dsa_c8_kv,
    mk::operators::PackScatterDsaC8KvTilingData,
    mk::operators::definePackScatterDsaC8KvSchema,
    mk::operators::PackScatterDsaC8KvTilingFunc,
    {
        "pack_scatter_dsa_c8_kv",
        "pack_scatter_dsa_c8_kv",
        "./operators/pack_scatter_dsa_c8_kv/op_kernel/pack_scatter_dsa_c8_kv.cpp",
        blade::TileOpTypeVector,
    });
