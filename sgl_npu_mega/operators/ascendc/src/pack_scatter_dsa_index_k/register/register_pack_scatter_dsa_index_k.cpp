#include "register_pack_scatter_dsa_index_k.h"
#include "op_host/pack_scatter_dsa_index_k_tiling.h"
#include "blade.h"

#include <stdexcept>
#include <vector>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder definePackScatterDsaIndexKSchema() {
    auto op = schemaBuilder("pack_scatter_dsa_index_k")
        .inputs("k", "scale", "slot_mapping", "k_cache_in", "scale_cache_in")
        .outputs("k_cache_out", "scale_cache_out");

    op.output("k_cache_out").like(op.input("k_cache_in"))
        .shape({dim("k_cache_in", 0), dim("k_cache_in", 1)}).poolHint(MemoryPool::External);
    op.output("scale_cache_out").like(op.input("scale_cache_in"))
        .shape({dim("scale_cache_in", 0), dim("scale_cache_in", 1)}).poolHint(MemoryPool::External);

    const auto full = axismap::all();
    for (const char *name : {"k_cache_out", "scale_cache_out"}) {
        op.outputTile(name)
            .tileDims("s", "b")
            .reads("k", {full, full})
            .reads("scale", {full, full})
            .reads("slot_mapping", {full})
            .reads("k_cache_in", {full, full})
            .reads("scale_cache_in", {full, full});
    }

    return op;
}

std::vector<blade::TileSize> PackScatterDsaIndexKTilingFunc(
    const OpTilingContext &ctx,
    PackScatterDsaIndexKTilingData &tilingData) {
    if (ctx.inputs.size() < 5) {
        throw std::runtime_error(
            "pack_scatter_dsa_index_k expects k, scale, slot_mapping, "
            "k_cache_in, scale_cache_in");
    }
    const auto &kShape = ctx.inputs[0].shape;
    const auto &scaleShape = ctx.inputs[1].shape;
    const auto &slotShape = ctx.inputs[2].shape;
    const auto &kCacheShape = ctx.inputs[3].shape;
    const auto &scaleCacheShape = ctx.inputs[4].shape;
    if (kShape.size() != 2 || scaleShape.size() != 2 || slotShape.size() != 1 ||
        kCacheShape.size() != 2 || scaleCacheShape.size() != 2) {
        throw std::runtime_error("pack_scatter_dsa_index_k input ranks mismatch");
    }
    const int64_t rows = kShape[0];
    const int64_t numSlots = ctx.attrs.get<int64_t>("num_slots", 0);
    auto elementBytes = [](DType dtype) -> int64_t {
        switch (dtype) {
            case DType::FP8_E4M3:
            case DType::U8:
                return 1;
            case DType::F32:
                return 4;
            default:
                return -1;
        }
    };
    const auto kDtype = ctx.inputs[0].dtype;
    const auto scaleDtype = ctx.inputs[1].dtype;
    const auto kCacheDtype = ctx.inputs[3].dtype;
    const auto scaleCacheDtype = ctx.inputs[4].dtype;
    if (!((kDtype == DType::FP8_E4M3 || kDtype == DType::U8) &&
          (kCacheDtype == DType::FP8_E4M3 || kCacheDtype == DType::U8) &&
          (scaleDtype == DType::F32 || scaleDtype == DType::U8) &&
          (scaleCacheDtype == DType::F32 || scaleCacheDtype == DType::U8))) {
        throw std::runtime_error(
            "pack_scatter_dsa_index_k expects fp8/u8 k and f32/u8 scale");
    }
    const int64_t kBytes = kShape[1] * elementBytes(kDtype);
    const int64_t scaleBytes = scaleShape[1] * elementBytes(scaleDtype);

    if (rows <= 0 || rows > static_cast<int64_t>(kPackScatterDsaIndexKMaxRows)) {
        throw std::runtime_error("pack_scatter_dsa_index_k rows out of supported window");
    }
    if (kBytes <= 0 || scaleBytes <= 0 || scaleShape[0] != rows ||
        slotShape[0] != rows) {
        throw std::runtime_error("pack_scatter_dsa_index_k row counts must match");
    }
    if (numSlots <= 0 || kCacheShape[0] != numSlots || scaleCacheShape[0] != numSlots) {
        throw std::runtime_error("pack_scatter_dsa_index_k num_slots must match caches");
    }
    if (kCacheShape[1] * elementBytes(kCacheDtype) != kBytes ||
        scaleCacheShape[1] * elementBytes(scaleCacheDtype) != scaleBytes) {
        throw std::runtime_error("pack_scatter_dsa_index_k cache row widths must match");
    }
    if (kBytes != 128 || scaleBytes != 4) {
        throw std::runtime_error(
            "pack_scatter_dsa_index_k expects 128-byte k rows and 4-byte scales");
    }

    const bool slotIsI64 = (ctx.inputs[2].dtype == DType::I64);
    if (!slotIsI64 && ctx.inputs[2].dtype != DType::I32) {
        throw std::runtime_error("pack_scatter_dsa_index_k slot_mapping must be I32 or I64");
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
    tilingData.kBytes = static_cast<uint32_t>(kBytes);
    tilingData.scaleBytes = static_cast<uint32_t>(scaleBytes);
    tilingData.slotIsI64 = slotIsI64 ? 1u : 0u;
    tilingData.blocks = static_cast<uint32_t>(blocks);

    std::vector<blade::TileSize> tiles;
    tiles.push_back(blade::repeatedTile("k_cache_out", {numSlots, kCacheShape[1]}, blocks));
    tiles.push_back(
        blade::repeatedTile("scale_cache_out", {numSlots, scaleCacheShape[1]}, blocks));
    return tiles;
}

}  // namespace mk::operators

MK_DEFINE_OP(pack_scatter_dsa_index_k,
    mk::operators::PackScatterDsaIndexKTilingData,
    mk::operators::definePackScatterDsaIndexKSchema,
    mk::operators::PackScatterDsaIndexKTilingFunc,
    {
        "pack_scatter_dsa_index_k",
        "pack_scatter_dsa_index_k",
        "./operators/pack_scatter_dsa_index_k/op_kernel/pack_scatter_dsa_index_k.cpp",
        blade::TileOpTypeVector,
    });
