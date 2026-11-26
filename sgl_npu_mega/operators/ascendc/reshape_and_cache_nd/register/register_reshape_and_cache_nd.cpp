#include "register_reshape_and_cache_nd.h"
#include "op_host/reshape_and_cache_tiling.h"
#include "op_host/reshape_and_cache_tiling_data.h"
#include "blade.h"

#include <iostream>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineReshapeAndCacheSchema() {
    using namespace blade;
    // keyIn/valueIn: 2D [numTokens, kvDim] (flat K/V data)
    // keyCacheIn/valueCacheIn: 2D [numSlots, kvDim] (KV cache, external)
    // slotMapping: [numTokens] int32
    // Outputs: keyCacheOut/valueCacheOut same shape as keyCacheIn/valueCacheIn
    auto op = schemaBuilder("reshape_and_cache_nd")
                  .inputs("keyIn", "valueIn", "keyCacheIn", "valueCacheIn", "slotMapping")
                  .outputs("keyCacheOut", "valueCacheOut");
    op.output("keyCacheOut").shapeLike(op.input("keyCacheIn")).poolHint(MemoryPool::External);
    op.output("valueCacheOut").shapeLike(op.input("valueCacheIn")).poolHint(MemoryPool::External);
    op.outputTile("keyCacheOut")
            .tileDims("s", "d")
            .reads("keyIn", {axismap::dim("s"), axismap::all()})
            .reads("valueIn", {axismap::dim("s"), axismap::all()})
            .reads("slotMapping", {axismap::dim("s")})
            .reads("keyCacheIn", {axismap::all(), axismap::all()})
            .reads("valueCacheIn", {axismap::all(), axismap::all()});
    op.outputTile("valueCacheOut")
        .tileDims("s", "d")
        .reads("valueIn", {axismap::dim("s"), axismap::all()})
        .reads("slotMapping", {axismap::dim("s")})
        .reads("valueCacheIn", {axismap::all(), axismap::all()});
    return op;
}

std::vector<blade::TileSize> ReshapeAndCacheTilingFunc(
    const OpTilingContext &ctx,
    ReshapeAndCacheOpArgs &tilingData) {

    const auto &keyShape = ctx.inputs[0].shape;
    const auto &valueShape = ctx.inputs[1].shape;

    auto numTokens = static_cast<uint32_t>(keyShape[0]);

    // For 2D inputs: kvHeads and headDim from attrs
    // For 3D inputs: derive from shape directly
    uint32_t numHeads, headSizeK, headSizeV;
    if (keyShape.size() == 3) {
        numHeads = static_cast<uint32_t>(keyShape[1]);
        headSizeK = static_cast<uint32_t>(keyShape[2]);
        headSizeV = static_cast<uint32_t>(valueShape[2]);
    } else {
        // 2D: [numTokens, kvHeads * headDim]
        int64_t kvHeadsAttr = ctx.attrs.get<int64_t>("kv_heads", 0);
        int64_t headDimAttr = ctx.attrs.get<int64_t>("head_dim", 0);
        numHeads = static_cast<uint32_t>(kvHeadsAttr);
        headSizeK = static_cast<uint32_t>(headDimAttr);
        headSizeV = static_cast<uint32_t>(headDimAttr);
    }
    uint32_t tileNum = numTokens;

    // Read offset/stride from attrs, with shape-derived defaults
    // strideK = keyIn row stride (default: keyIn.shape[1])
    // strideV = valueIn row stride (default: valueIn.shape[1])
    uint32_t offsetK = static_cast<uint32_t>(ctx.attrs.get<int64_t>("offsetK", 0));
    uint32_t offsetV = static_cast<uint32_t>(ctx.attrs.get<int64_t>("offsetV", 0));
    uint32_t strideK = static_cast<uint32_t>(ctx.attrs.get<int64_t>("strideK", keyShape.size() >= 2 ? keyShape[1] : numHeads * headSizeK));
    uint32_t strideV = static_cast<uint32_t>(ctx.attrs.get<int64_t>("strideV", valueShape.size() >= 2 ? valueShape[1] : numHeads * headSizeV));

    uint64_t dataType = 1; // fp16
    std::vector<uint64_t> kShape{(uint64_t)numTokens, (uint64_t)numHeads, (uint64_t)headSizeK};
    std::vector<uint64_t> vShape{(uint64_t)numTokens, (uint64_t)numHeads, (uint64_t)headSizeV};

    ReshapeAndCacheTilingData fullTiling;
    ReshapeAndCacheTilingND(kShape, vShape, dataType, tileNum, fullTiling,
        offsetK, offsetV, strideK, strideV);

    // IO pointer fields are unused in MegaKernel (IO comes from ios[]),
    // but must be present to match kernel's expected tiling layout.
    tilingData.keyIn = nullptr;
    tilingData.valueIn = nullptr;
    tilingData.keyCacheIn = nullptr;
    tilingData.valueCacheIn = nullptr;
    tilingData.slotMapping = nullptr;
    tilingData.keyCacheOut = nullptr;
    tilingData.valueCacheOut = nullptr;

    tilingData.numTokens = fullTiling.numTokens;
    tilingData.numHeads = fullTiling.numHeads;
    tilingData.headSizeK = fullTiling.headSizeK;
    tilingData.headSizeV = fullTiling.headSizeV;
    tilingData.typeByte = fullTiling.typeByte;
    tilingData.tilingKey = fullTiling.tilingKey;
    tilingData.offsetK = fullTiling.offsetK;
    tilingData.offsetV = fullTiling.offsetV;
    tilingData.strideK = fullTiling.strideK;
    tilingData.strideV = fullTiling.strideV;

    // Single tile covering the entire KV cache. Kernel handles token-level
    // parallelism internally via AllocateTask/perCoreTaskNum_.
    const auto &keyCacheShape = ctx.inputs[2].shape;
    const auto &valueCacheShape = ctx.inputs[3].shape;

    return {
        blade::repeatedTile("keyCacheOut", std::vector<int64_t>(keyCacheShape.begin(), keyCacheShape.end()), tilingData.numTokens),
        blade::repeatedTile("valueCacheOut", std::vector<int64_t>(valueCacheShape.begin(), valueCacheShape.end()), tilingData.numTokens)
    };
}

} // namespace mk::operators

MK_DEFINE_OP(reshape_and_cache_nd,
    mk::operators::ReshapeAndCacheOpArgs,
    mk::operators::defineReshapeAndCacheSchema,
    mk::operators::ReshapeAndCacheTilingFunc,
    {
        "reshape_and_cache_nd", "reshape_and_cache_nd", "./operators/reshape_and_cache_nd/kernel/reshape_and_cache_nd.cpp", blade::TileOpTypeVector,
    }
);
