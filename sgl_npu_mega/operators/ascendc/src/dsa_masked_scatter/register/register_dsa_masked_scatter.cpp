#include "blade.h"
#include "op_host/dsa_masked_scatter_tiling.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

MK_DECLARE_OP(dsa_masked_scatter, 1);

namespace mk::operators {
using namespace blade;

SchemaBuilder defineDsaMaskedScatter()
{
    auto op = schemaBuilder("dsa_masked_scatter")
        .inputs("table", "rows", "mask", "values")
        .outputs("table_ref");
    op.output("table_ref").like(op.input("table"))
        .shape({dim("table", 0), dim("table", 1)}).poolHint(MemoryPool::External);
    // Indexed scatter writes an external alias. The full table dependency also
    // orders prior readers and subsequent KPool or attention consumers.
    const auto full = axismap::all();
    op.outputTile("table_ref").tileDims("slot", "column")
        .reads("table", {full, full}).reads("rows", {full})
        .reads("mask", {full}).reads("values", {full, full});
    return op;
}

std::vector<TileSize> tileDsaMaskedScatter(const OpTilingContext &ctx, DsaMaskedScatterTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 4 || in[0].shape.size() != 2 || in[1].shape.size() != 1 ||
        in[2].shape.size() != 1 || in[3].shape.size() != 2) {
        throw std::runtime_error("Invalid DSA masked scatter bindings");
    }
    const int64_t slots = in[0].shape[0], cols = in[0].shape[1], rows = in[1].shape[0];
    const auto dtype = in[0].dtype;
    if (slots <= 0 || slots > std::numeric_limits<uint32_t>::max() || cols <= 0 ||
        (dtype != DType::BF16 && dtype != DType::F32) || in[3].dtype != dtype ||
        rows <= 0 || rows > kDsaScatterMaxRows || in[2].shape[0] != rows ||
        in[3].shape[0] != rows || in[3].shape[1] != cols ||
        (in[1].dtype != DType::I32 && in[1].dtype != DType::I64) || in[2].dtype != DType::U8) {
        throw std::runtime_error("Invalid DSA masked scatter geometry or dtype");
    }
    const uint32_t elemBytes = dtype == DType::BF16 ? 2 : 4;
    if (cols > kDsaScatterMaxRowBytes / elemBytes) {
        throw std::runtime_error("DSA masked scatter row exceeds the UB window");
    }
    const auto blocks = std::clamp<int64_t>(ctx.attrs.get<int64_t>("blocks", 1), 1, rows);
    data = {uint32_t(rows), uint32_t(slots), uint32_t(cols) * elemBytes,
            in[1].dtype == DType::I64 ? 8u : 4u, ctx.attrs.get<int64_t>("protect_zero", 0) ? 1u : 0u};
    return {repeatedTile("table_ref", {slots, cols}, blocks)};
}
}  // namespace mk::operators

MK_DEFINE_OP(dsa_masked_scatter,
    mk::operators::DsaMaskedScatterTiling,
    mk::operators::defineDsaMaskedScatter,
    mk::operators::tileDsaMaskedScatter,
    {
        "dsa_masked_scatter",
        "dsa_masked_scatter",
        "./operators/dsa_masked_scatter/op_kernel/dsa_masked_scatter.cpp",
        blade::TileOpTypeVector,
    });
