#include "register_flash_attention_infer.h"
#include "op_host/fai_tiling.h"
#include "op_host/common_type.hpp"
#include "blade.h"

#include <cstdint>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineFaiSchema() {
    using namespace blade;
    // FAI kernel: each tile processes numHeadsInTile heads for one batch.
    // Tile parallelism: batch * (numHeadsTotal / numHeadsInTile) tiles.
    // All inputs are read in full (paged KV cache, mask, etc.).
    auto op = schemaBuilder("tiled_fai")
                  .inputs("q", "k", "v", "mask", "blockTables", "qSeq", "kvSeq", "faiWorkspace_s", "faiWorkspace_p",
                      "faiWorkspace_o", "faiWorkspace_oUpdate", "faiWorkspace_tilingDevice")
                  .outputs("o");
    op.output("o").shapeLike(op.input("q"));
    // Tile over tokens (s) and head-dim (d) to match FAI head-group parallelism.
    // Each tile reads all of K, V, mask, blockTables, qSeq, kvSeq.
    op.outputTile("o")
        .tileDims("s", "d")
        .reads("q", {axismap::dim("s"), axismap::all()})
        .reads("k", {axismap::all(), axismap::all()})
        .reads("v", {axismap::all(), axismap::all()})
        .reads("mask", {axismap::all(), axismap::all()})
        .reads("blockTables", {axismap::all(), axismap::all()})
        .reads("qSeq", {axismap::all()})
        .reads("kvSeq", {axismap::all()});
    op.inlineSync();
    return op;
}

std::vector<blade::TileSize> FaiTilingFunc(
    const OpTilingContext &ctx,
    FaiOpArgs &tilingData) {

    // Read attrs
    int64_t numHeadsAttr = ctx.attrs.get<int64_t>("numHeads", 0);
    int64_t numKvHeadsAttr = ctx.attrs.get<int64_t>("numKvHeads", 0);
    int64_t headDimAttr = ctx.attrs.get<int64_t>("headDim", 0);
    int64_t numBlocksAttr = ctx.attrs.get<int64_t>("numBlocks", 0);
    int64_t blockSizeAttr = ctx.attrs.get<int64_t>("blockSize", 128);
    int64_t batchAttr = ctx.attrs.get<int64_t>("batch", 1);
    int64_t maskTypeAttr = ctx.attrs.get<int64_t>("maskType", 1);
    int64_t numHeadsInTileAttr = ctx.attrs.get<int64_t>("numHeadsInTile", 16);
    int64_t maxKvSeqLenAttr = ctx.attrs.get<int64_t>("maxKvSeqLen", 1);
    int64_t seqLenAttr = ctx.attrs.get<int64_t>("seq_len", 1);

    uint32_t numHeadsInTile = static_cast<uint32_t>(numHeadsInTileAttr);
    uint32_t groupSize = static_cast<uint32_t>(numHeadsAttr / numKvHeadsAttr);
    uint32_t kvHeadsInTile = (numHeadsInTile + groupSize - 1) / groupSize;

    uint32_t seqLen = static_cast<uint32_t>(seqLenAttr);
    

    // Build FAInfo for tiling
    FAInfo faInfo;
    faInfo.numTokens = static_cast<int32_t>(ctx.inputs[0].shape[0]);
    faInfo.numHeads = static_cast<int32_t>(numHeadsInTile);
    faInfo.numHeadsTotal = static_cast<int32_t>(numHeadsAttr);
    faInfo.embeddingSize = static_cast<int32_t>(headDimAttr);
    faInfo.numBlocks = static_cast<int32_t>(numBlocksAttr);
    faInfo.blockSize = static_cast<int32_t>(blockSizeAttr);
    faInfo.kvHeads = static_cast<int32_t>(kvHeadsInTile);
    faInfo.kvHeadsTotal = static_cast<int32_t>(numKvHeadsAttr);
    faInfo.batch = static_cast<int32_t>(batchAttr);
    faInfo.maskType = static_cast<MaskType>(maskTypeAttr);

    // Compute tiling parameters
#ifdef ENABLE_PLATFORM_A3
    uint32_t blockDim = 24;  // match aclrtLaunchMega aicore count
#else
    uint32_t blockDim = 20;  // match aclrtLaunchMega aicore count
#endif
    FATilingData faTilingData;
    FAInferTiling::GetFATilingParam(faInfo, blockDim, faTilingData, maxKvSeqLenAttr);

    // Set FaiOpArgs tilingData fields (only the tail 3 fields of fai_args).
    // The first 16 fields go into io[0..15] and are populated in forward().
    tilingData.batch = static_cast<uint64_t>(batchAttr);
    tilingData.numHeadsTotal = static_cast<uint64_t>(numHeadsAttr);
    tilingData.q_seq_len = seqLen;
    tilingData.numHeadsInTile = numHeadsInTile;
    tilingData.kvHeadsInTile = kvHeadsInTile;
    tilingData.headDim = static_cast<uint64_t>(headDimAttr);

    // Save FATilingData for H2D copy in build() — avoids recomputing FAInfo/GetFATilingParam
    tilingData.faTilingData = faTilingData;

    // Number of tiles = batch * (numHeadsTotal / numHeadsInTile).
    // Each tile processes numHeadsInTile heads for one batch item.
    // The kernel uses tileIdx = batchId * tilePerBatch + headTId.
    uint32_t tilePerBatch = (numHeadsAttr + numHeadsInTile - 1) / numHeadsInTile;
    uint32_t numTiles = static_cast<uint32_t>(batchAttr) * tilePerBatch;

    // Return tile sizes: s=numTokens, d=qSize/tilePerBatch (each tile covers numHeadsInTile heads)
    const auto &qShape = ctx.inputs[0].shape;
    int64_t tileDimD = qShape[1] / tilePerBatch;  // qSize / tilePerBatch
    return {
        blade::TileSize{"o", std::vector<int64_t>{static_cast<int64_t>(tilingData.q_seq_len), tileDimD}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(tiled_fai,
    mk::operators::FaiOpArgs,
    mk::operators::defineFaiSchema,
    mk::operators::FaiTilingFunc,
    {
        "tiled_fai_mk", "flash_attention_infer", "./operators/flash_attention_infer/flash_attention_infer.cpp", blade::TileOpTypeMix,
    }
);
