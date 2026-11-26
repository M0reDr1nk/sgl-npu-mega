#include "register_rope.h"
#include "op_host/rope_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineRopeSchema() {
    using namespace blade;
    auto op = schemaBuilder("rope").inputs("position", "query", "key", "cosSinCache").outputs("queryOut", "keyOut");
    op.output("queryOut").shapeLike(op.input("query"));
    op.output("keyOut").shapeLike(op.input("key"));
    op.outputTile("queryOut")
        .tileDims("s", "hd")
        .reads("query", {axismap::dim("s"), axismap::all()})
        .reads("key", {axismap::dim("s"), axismap::all()})
        .reads("position", {axismap::dim("s")})
        .reads("cosSinCache", {axismap::all(), axismap::all()});
    op.outputTile("keyOut")
        .tileDims("s", "hd")
        .reads("key", {axismap::dim("s"), axismap::all()})
        .reads("position", {axismap::dim("s")})
        .reads("cosSinCache", {axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> RopeTilingFunc(
    const OpTilingContext &ctx,
    RopeOpArgs &tilingData) {

    int64_t dtypeAttr = ctx.attrs.get<int64_t>("dtype", 1);
    uint64_t dataType = static_cast<uint64_t>(dtypeAttr);
    int32_t numTokens = ctx.inputs[1].shape[0];
    uint32_t tileNum = numTokens;
    int32_t rotaryDim = static_cast<int32_t>(
        ctx.attrs.get<int64_t>("rotary_dim", 0));
    if (rotaryDim <= 0) {
        rotaryDim = static_cast<int32_t>(ctx.inputs[3].shape[1]);
    }
    int32_t headDim = static_cast<int32_t>(
        ctx.attrs.get<int64_t>("head_size", 0));
    if (headDim <= 0) {
        headDim = rotaryDim;
    }
    int32_t numHeads = static_cast<int32_t>(ctx.attrs.get<int64_t>("num_q_heads", ctx.inputs[1].shape[1] / headDim));
    int32_t kvHeads = static_cast<int32_t>(ctx.attrs.get<int64_t>("num_kv_heads", ctx.inputs[2].shape[1] / headDim));
    int32_t qStride = numHeads * headDim;
    int32_t kStride = kvHeads * headDim;
    bool isNeoxStyle = true;

    std::vector<uint64_t> cosSinCacheShape{(uint64_t)numTokens, (uint64_t)rotaryDim};
    std::vector<uint64_t> queryOutShape{(uint64_t)numTokens, (uint64_t)numHeads * (uint64_t)headDim};

    TilingRopeWithSinCosCache(numHeads, kvHeads, headDim, qStride, kStride, isNeoxStyle, {},
        queryOutShape, cosSinCacheShape, dataType, tileNum, tilingData);

    tilingData.dataType = dataType;

    return {
        TileSize{"queryOut", std::vector<int64_t>{static_cast<int64_t>(numTokens / tileNum), static_cast<int64_t>(numHeads * headDim)}},
        TileSize{"keyOut", std::vector<int64_t>{static_cast<int64_t>(numTokens / tileNum), static_cast<int64_t>(kvHeads * headDim)}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(rope,
    mk::operators::RopeOpArgs,
    mk::operators::defineRopeSchema,
    mk::operators::RopeTilingFunc,
    {
        "rope_with_sin_cos_cache", "rope", "./operators/rope/kernel/rope.cpp", blade::TileOpTypeVector,
    }
);
