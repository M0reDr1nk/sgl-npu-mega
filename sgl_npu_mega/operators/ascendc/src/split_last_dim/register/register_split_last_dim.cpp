#include "blade.h"
#include "op_host/split_last_dim_tiling.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

MK_DECLARE_OP(split_last_dim, 2);

namespace mk::operators {

using namespace blade;

SchemaBuilder defineSplitLastDim()
{
    auto op = schemaBuilder("split_last_dim")
        .inputs("x")
        .outputs("first", "second");
    op.output("first").like(op.input("x"))
        .shape({dim("x", 0), attr("first_width")})
        .poolHint(MemoryPool::Recyclable);
    op.output("second").like(op.input("x"))
        .shape({dim("x", 0), dim("x", 1) - attr("first_width")})
        .poolHint(MemoryPool::Recyclable);
    const auto full = axismap::all();
    op.outputTile("first").tileDims("m", "n").reads("x", {full, full});
    op.outputTile("second").tileDims("m", "n").reads("x", {full, full});
    return op;
}

std::vector<TileSize> tileSplitLastDim(const OpTilingContext &ctx, SplitLastDimTilingData &data)
{
    if (ctx.inputs.size() != 1 || ctx.inputs[0].shape.size() != 2) {
        throw std::runtime_error("split_last_dim expects a single 2D input tensor");
    }
    const auto &shape = ctx.inputs[0].shape;
    const int64_t rows = shape[0];
    const int64_t totalWidth = shape[1];
    const int64_t firstWidth = ctx.attrs.get<int64_t>("first_width", 0);
    const int64_t secondWidth = totalWidth - firstWidth;
    if (ctx.inputs[0].dtype != DType::BF16 || rows <= 0 || firstWidth <= 0 || secondWidth <= 0) {
        throw std::runtime_error("split_last_dim invalid dtype or dimensions");
    }
    const uint32_t totalBytes = static_cast<uint32_t>(totalWidth * 2);
    const uint32_t firstBytes = static_cast<uint32_t>(firstWidth * 2);
    const uint32_t secondBytes = static_cast<uint32_t>(secondWidth * 2);
    if ((firstBytes % kSplitLastDimDmaAlign) != 0 ||
        (secondBytes % kSplitLastDimDmaAlign) != 0 ||
        totalBytes > kSplitLastDimMaxRowBytes) {
        throw std::runtime_error("split_last_dim requires 32B-aligned widths within UB budget");
    }
    const int64_t reqBlocks = ctx.attrs.get<int64_t>("blocks", 1);
    const int64_t blocks = std::clamp<int64_t>(reqBlocks, 1, std::min<int64_t>(rows, 64));
    data.rows = static_cast<uint32_t>(rows);
    data.totalBytes = totalBytes;
    data.firstBytes = firstBytes;
    data.secondBytes = secondBytes;
    data.blocks = static_cast<uint32_t>(blocks);
    return {
        repeatedTile("first", {rows, firstWidth}, blocks),
        repeatedTile("second", {rows, secondWidth}, blocks),
    };
}

}  // namespace mk::operators

MK_DEFINE_OP(split_last_dim,
    mk::operators::SplitLastDimTilingData,
    mk::operators::defineSplitLastDim,
    mk::operators::tileSplitLastDim,
    {
        "split_last_dim",
        "split_last_dim",
        "./operators/split_last_dim/op_kernel/split_last_dim.cpp",
        blade::TileOpTypeVector,
    });
