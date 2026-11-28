#include "register_rain_fusion_attention.h"
#include "op_host/rain_fusion_attention_tiling.h"
#include "blade.h"
#include <cmath>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineRainFusionAttentionSchema() {
    using namespace blade;
    auto op = schemaBuilder("rain_fusion_attention").inputs("q", "k", "v",  "select_idx", "select_num_idx", "block_shape",
                "actual_seq_lengths","actual_seq_lengths_kv","workspace_s","workspace_p","workspace_o_tmp", "workspace_o_update","block_table","debug_buf")
                  .outputs("y");
    
    op.output("y").like(op.input("q")).shape({dim("q", 0), dim("q", 1), dim("q", 2)}).poolHint(MemoryPool::Recyclable);

    op.outputTile("y")
        .tileDims("s", "h", "d")
        .reads("q", {axismap::dim("s"), axismap::dim("h"), axismap::all()})
        .reads("k", {axismap::all(), axismap::all(), axismap::all()})
        .reads("v", {axismap::all(), axismap::all(), axismap::all()})
        .reads("select_idx", {axismap::all(), axismap::all(), axismap::all()})
        .reads("select_num_idx", {axismap::all(), axismap::all()})
        .reads("block_shape", {axismap::all()})
        .reads("actual_seq_lengths", {axismap::all()})
        .reads("actual_seq_lengths_kv", {axismap::all()});

    return op;

}

namespace {
 
constexpr uint32_t BASIC_BLOCK_SIZE = 128;
constexpr uint32_t WORKSPACE_BLOCK_SIZE_DB = 131072;
constexpr uint32_t NUM3 = 3;
 
template <typename T>
uint32_t CeilDiv(T x, T y)
{
    return y == 0 ? static_cast<uint32_t>(x) : static_cast<uint32_t>((x + y - 1) / y);
}
 
uint32_t FloatToBits(float value)
{
    union {
        float f;
        uint32_t u;
    } caster;
    caster.f = value;
    return caster.u;
}
 
} // namespace

std::vector<blade::TileSize> RainFusionTilingFunc(
    const OpTilingContext &ctx,
    Mega::RainFusionForwardTilingData &tilingData)
{
    const auto &qShape = ctx.inputs[0].shape;
    const auto &kShape = ctx.inputs[1].shape;
    const auto &vShape = ctx.inputs[2].shape;
    const auto &selectIdxShape = ctx.inputs[3].shape;
    const auto &selectNumIdxShape = ctx.inputs[4].shape;
    const auto &blockShapeInputShape = ctx.inputs[5].shape;
    const auto &actualSeqLengthsShape = ctx.inputs[6].shape;
    const auto &actualSeqLengthsKvShape = ctx.inputs[7].shape;
 
    if (qShape.size() != 3 || kShape.size() != 3 || vShape.size() != 3) {
        throw std::runtime_error("RainFusionAttention: q/k/v must be TND 3D tensors.");
    }
    if (selectIdxShape.size() != 3 || selectNumIdxShape.size() != 2) {
        throw std::runtime_error("RainFusionAttention: select_idx must be 3D and select_num_idx must be 2D.");
    }
    if (blockShapeInputShape.empty() || blockShapeInputShape[0] < 2) {
        throw std::runtime_error("RainFusionAttention: block_shape must contain at least two elements.");
    }
    if (actualSeqLengthsShape.size() != 1 || actualSeqLengthsKvShape.size() != 1) {
        throw std::runtime_error("RainFusionAttention: actual_seq_lengths inputs must be 1D.");
    }
 
    uint32_t totalQToken = static_cast<uint32_t>(qShape[0]);
    uint32_t numHeads = static_cast<uint32_t>(qShape[1]);
    uint32_t headDim = static_cast<uint32_t>(qShape[2]);
 
    uint32_t totalKvToken = static_cast<uint32_t>(kShape[0]);
    uint32_t numKvHeads = static_cast<uint32_t>(kShape[1]);
    uint32_t kHeadDim = static_cast<uint32_t>(kShape[2]);
    uint32_t vNumKvHeads = static_cast<uint32_t>(vShape[1]);
    uint32_t vHeadDim = static_cast<uint32_t>(vShape[2]);
 
    if (numHeads == 0 || numKvHeads == 0) {
        throw std::runtime_error("RainFusionAttention: numHeads and numKvHeads must be non-zero.");
    }
    if (headDim != 64 && headDim != 128) {
        throw std::runtime_error("RainFusionAttention: headDim must be 64 or 128.");
    }
    if (kHeadDim != headDim || vHeadDim != headDim) {
        throw std::runtime_error("RainFusionAttention: Q/K/V headDim mismatch.");
    }
    if (vNumKvHeads != numKvHeads) {
        throw std::runtime_error("RainFusionAttention: K/V numKvHeads mismatch.");
    }
    //GQA / MQA attention, multi Q head share one KV-head 
    if (numHeads % numKvHeads != 0) {
        throw std::runtime_error("RainFusionAttention: numHeads must be divisible by numKvHeads.");
    }
 
    if (selectIdxShape[1] != static_cast<int64_t>(numHeads) ||
        selectNumIdxShape[0] != selectIdxShape[0] ||
        selectNumIdxShape[1] != static_cast<int64_t>(numHeads)) {
        throw std::runtime_error("RainFusionAttention: select_idx/select_num_idx shape mismatch.");
    }
    //  eg: actualSeqLengthsShape = [64,128,256] , batch[0], Qtoken = 64
    uint32_t batchSize = static_cast<uint32_t>(actualSeqLengthsShape[0]);
    if (batchSize == 0 || actualSeqLengthsKvShape[0] != static_cast<int64_t>(batchSize)) {
        throw std::runtime_error("RainFusionAttention: actual_seq_lengths batch mismatch.");
    }
 
    // Host tiling cannot read block_shape tensor value, so block_m/block_n must be provided as attrs.
    uint32_t blockShapeX = static_cast<uint32_t>(ctx.attrs.get<int64_t>("block_m", 128));
    uint32_t blockShapeY = static_cast<uint32_t>(ctx.attrs.get<int64_t>("block_n", 128));
 
    if (blockShapeX == 0 || blockShapeY == 0) {
        throw std::runtime_error("RainFusionAttention: block_m/block_n must be positive.");
    }
    if (blockShapeY % BASIC_BLOCK_SIZE != 0) {
        throw std::runtime_error("RainFusionAttention: block_n must be divisible by 128.");
    }
 
    uint32_t groupSize = numHeads / numKvHeads;
    // [T, headNum, maxKvBlockNum] 
    uint32_t maxKvBlockNum = static_cast<uint32_t>(selectIdxShape[2]);
    uint32_t maxNumBlocksPerBatch = maxKvBlockNum * numHeads;
 
    uint32_t maxQSeqLen = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("max_q_seq_len", CeilDiv(totalQToken, batchSize)));
    uint32_t maxKvSeqLen = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("max_kv_seq_len", CeilDiv(totalKvToken, batchSize)));
 
    uint32_t maskType = static_cast<uint32_t>(ctx.attrs.get<int64_t>("mask_type", 0));
    uint32_t sparseMode = static_cast<uint32_t>(ctx.attrs.get<int64_t>("sparse_mode", 0));
    uint32_t layout = static_cast<uint32_t>(ctx.attrs.get<int64_t>("layout", 0)); // 0 fp16 1 bf16
    uint32_t dtype = static_cast<uint32_t>(ctx.attrs.get<int64_t>("dtype", 0));
    uint32_t innerPrecise = static_cast<uint32_t>(ctx.attrs.get<int64_t>("inner_precise", 1));
    // 0=float32 softmax, 1=fp16 softmax
 
    if (innerPrecise > 1) {
        throw std::runtime_error("RainFusionAttention: inner_precise must be 0 or 1.");
    }
 
    float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
 
    tilingData.batchSize = batchSize;
    tilingData.numHeads = numHeads;
    tilingData.numKvHeads = numKvHeads;
    tilingData.headDim = headDim;
 
    tilingData.totalQToken = totalQToken;
    tilingData.totalKvToken = totalKvToken;
    tilingData.maxQSeqLen = maxQSeqLen;
    tilingData.maxKvSeqLen = maxKvSeqLen;
 
    tilingData.blockShapeX = blockShapeX;
    tilingData.blockShapeY = blockShapeY;
    tilingData.blockM = blockShapeX;
    tilingData.blockN = blockShapeY;
    tilingData.qTileSize = BASIC_BLOCK_SIZE;
 
    // select_idx.shape[0] is Q big-block count, not execution tile count.
    tilingData.selectQBlockNum = static_cast<uint32_t>(selectIdxShape[0]);
    tilingData.totalQBlocks = static_cast<uint32_t>(selectIdxShape[0]) * numHeads;
    tilingData.firstQBlockNum = batchSize == 0 ? 0 : tilingData.totalQBlocks / batchSize;
    tilingData.maxKvBlockNum = maxKvBlockNum;
    tilingData.maxNumBlocksPerBatch = maxNumBlocksPerBatch;
 
    tilingData.gqaGroupSize = groupSize;
    tilingData.queryLayout = 0;    // TND
    tilingData.kvCacheLayout = 0;  // TND
    tilingData.layout = layout;
    tilingData.dtype = dtype;
    tilingData.sparseMode = sparseMode;
    tilingData.maskType = maskType;
    tilingData.innerPrecise = innerPrecise;
 
    // Scheduling is owned by megakernel tileId/tileNum.
    tilingData.totalTaskNum = 0;
    tilingData.firstBatchTaskNum = 0;
    tilingData.blockDim = 0;
    tilingData.coreNum = 0;
    tilingData.numTiles = 0;
    tilingData.tilePerBatch = 0;
 
    tilingData.numHeadsInTile = 1;
    tilingData.kvHeadsInTile = 1;
    tilingData.useUniformQSeqlen = 0;
    tilingData.useUniformKvSeqlen = 0;
 
    tilingData.scaleValueBits = FloatToBits(scale);
    uint32_t blockDim_ = 24; // match aclrtLaunchMega aicore count
    tilingData.mm1OutSize = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    tilingData.smOnlineOutSize = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(uint16_t) * NUM3;
    tilingData.mm2OutSize = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    tilingData.updateSize = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3 ;
    tilingData.workSpaceSize = tilingData.mm1OutSize + tilingData.smOnlineOutSize + tilingData.mm2OutSize + tilingData.updateSize;
 
    tilingData.reserved0 = 0;
    tilingData.reserved1 = 0;
    tilingData.reserved2 = 0;
    tilingData.reserved3 = 0;
 
    return {
        blade::TileSize{"y", std::vector<int64_t>{
            static_cast<int64_t>(BASIC_BLOCK_SIZE),
            1,
            static_cast<int64_t>(headDim)}}
    };
}
} // namespace mk::operators

MK_DEFINE_OP(rain_fusion_attention,
    Mega::RainFusionForwardTilingData,
    mk::operators::defineRainFusionAttentionSchema,
    mk::operators::RainFusionTilingFunc,
    {
        "rain_fusion_attention",
        "rain_fusion_attention",
        "./operators/rain_fusion_attention/kernel/rain_fusion_attention.cpp",
        blade::TileOpTypeMix,
    }
);