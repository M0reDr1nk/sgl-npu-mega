#include "register_indexer_rope.h"

#include <cassert>

#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineIndexerRopeSchema()
{
    using namespace blade;
    auto op = schemaBuilder("indexer_rope")
                  .inputs("position", "query", "key", "cosSinCache")
                  .outputs("queryOut", "keyOut");

    op.output("queryOut").like(op.input("query")).shapeLike(op.input("query"));
    op.output("keyOut").like(op.input("key")).shapeLike(op.input("key"));

    op.outputTile("queryOut")
        .tileDims("t", "d")
        .reads("position", {axismap::dim("t")})
        .reads("query", {axismap::dim("t"), axismap::all()})
        .reads("key", {axismap::dim("t"), axismap::all()})
        .reads("cosSinCache", {axismap::all(), axismap::all()});
    op.outputTile("keyOut")
        .tileDims("t", "d")
        .reads("position", {axismap::dim("t")})
        .reads("key", {axismap::dim("t"), axismap::all()})
        .reads("cosSinCache", {axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> IndexerRopeTilingFunc(
    const OpTilingContext &ctx, IndexerRopeTilingData &t)
{
    constexpr int64_t kHeadDim = 128;
    constexpr int64_t kRopeDim = 64;

    assert(ctx.inputs[0].dtype == DType::I64);
    assert(ctx.inputs[1].dtype == DType::BF16);
    assert(ctx.inputs[2].dtype == DType::BF16);
    assert(ctx.inputs[3].dtype == DType::BF16);
    assert(ctx.inputs[0].shape.size() == 1);
    assert(ctx.inputs[1].shape.size() == 2);
    assert(ctx.inputs[2].shape.size() == 2);
    assert(ctx.inputs[3].shape.size() == 2);
    assert(ctx.inputs[1].shape[0] == ctx.inputs[2].shape[0]);
    assert(ctx.inputs[1].shape[0] == ctx.inputs[0].shape[0]);
    assert(ctx.inputs[1].shape[1] % kHeadDim == 0);
    assert(ctx.inputs[2].shape[1] % kHeadDim == 0);
    assert(ctx.inputs[3].shape[1] == kRopeDim);

    t.numTokens = static_cast<uint64_t>(ctx.inputs[1].shape[0]);
    t.numQHeads = static_cast<uint64_t>(ctx.inputs[1].shape[1] / kHeadDim);
    t.numKHeads = static_cast<uint64_t>(ctx.inputs[2].shape[1] / kHeadDim);
    t.headDim = kHeadDim;
    t.ropeDim = kRopeDim;
    t.queryStride = static_cast<uint64_t>(ctx.inputs[1].shape[1]);
    t.keyStride = static_cast<uint64_t>(ctx.inputs[2].shape[1]);
    t.cacheStride = static_cast<uint64_t>(ctx.inputs[3].shape[1]);

    return {
        TileSize{"queryOut", std::vector<int64_t>{1, ctx.inputs[1].shape[1]}},
        TileSize{"keyOut", std::vector<int64_t>{1, ctx.inputs[2].shape[1]}},
    };
}

} // namespace mk::operators

MK_DEFINE_OP(indexer_rope,
    mk::operators::IndexerRopeTilingData,
    mk::operators::defineIndexerRopeSchema,
    mk::operators::IndexerRopeTilingFunc,
    {
        "indexer_rope",
        "indexer_rope",
        "./operators/indexer_rope/register/op_kernel/indexer_rope.cpp",
        blade::TileOpTypeVector,
    });
