#include "register_quant_lightning_indexer.h"
#include "op_host/quant_lightning_indexer_tiling_data.h"
#include "blade.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineQuantLightningIndexerSchema()
{
    using namespace blade;

    auto op = schemaBuilder("quant_lightning_indexer")
                  .inputs("query",
                          "key",
                          "weights",
                          "query_dequant_scale",
                          "key_dequant_scale",
                          "actual_seq_lengths_query",
                          "actual_seq_lengths_key",
                          "block_table")
                  .outputs("sparse_indices");
    
    op.workspace("workspace").dtype(DType::U8).shape({dim("block_table", 1) * dim("key", 1) * cst(24*4*4)}).poolHint(MemoryPool::Recyclable);
    // Q 按 BSND 输出定义:
    // query: [B, Q_S, Q_N, D]
    // key:   [B, K_S, K_N, D] or PA [block_num, block_size, K_N, D]
    // out:   [B, Q_S, K_N, sparse_count]
    //
    // sparse_count_shape carries the dynamic TopK extent required by this MK schema API.
    // Fixed-S1 output domain: [B, S1, N2=1, sparseCount].
    op.output("sparse_indices")
        .dtype(DType::I32)
        .shape({dim("query", 0), dim("query", 1), dim("key", 2), attr("sparse_count")})
        .poolHint(MemoryPool::Recyclable);

    // MK owns the Cartesian-product scheduling over B/S1/N2/K. S2 remains an
    // inner kernel loop of the original arch35 implementation.
    op.coarse();
    // todo
    // op.outputTile("sparse_indices")
    //     .tileDims("b", "s1", "n2", "k")
    //     .reads("query", {axismap::dim("b"), axismap::dim("s1"), axismap::all(), axismap::all()})
    //     .reads("key", {axismap::all(), axismap::all(), axismap::dim("n2"), axismap::all()})
    //     .reads("weights", {axismap::dim("b"), axismap::dim("s1"), axismap::all()})
    //     .reads("query_dequant_scale", {axismap::dim("b"), axismap::dim("s1"), axismap::all()})
    //     .reads("key_dequant_scale", {axismap::all(), axismap::all(), axismap::dim("n2")})
    //     .reads("actual_seq_lengths_query", {axismap::all()})
    //     .reads("actual_seq_lengths_key", {axismap::all()})
    //     .reads("block_table", {axismap::all(), axismap::all()});
    op.inlineSync();
    return op;
}

namespace {

constexpr uint32_t IDX_QUERY = 0;
constexpr uint32_t IDX_KEY = 1;
constexpr uint32_t IDX_WEIGHTS = 2;
constexpr uint32_t IDX_QUERY_DEQUANT_SCALE = 3;
constexpr uint32_t IDX_KEY_DEQUANT_SCALE = 4;
constexpr uint32_t IDX_ACTUAL_SEQ_LENGTHS_QUERY = 5;
constexpr uint32_t IDX_ACTUAL_SEQ_LENGTHS_KEY = 6;
constexpr uint32_t IDX_BLOCK_TABLE = 7;

constexpr uint32_t HEAD_DIM_LIMIT = 128;
constexpr uint32_t SPARSE_LIMIT = 2048;
constexpr uint32_t G_SIZE_LIMIT = 64;
constexpr uint32_t G_SIZE_LIMIT_32_950 = 32;
constexpr uint32_t G_SIZE_LIMIT_950 = 24;
constexpr uint32_t G_SIZE_LIMIT_16_950 = 16;
constexpr uint32_t G_SIZE_LIMIT_8_950 = 8;
constexpr uint32_t BLOCK_SIZE_LIMIT = 1024;
constexpr uint32_t BLOCK_SIZE_FACTOR = 16;
constexpr uint32_t S1_BASE_SIZE = 4;
constexpr uint32_t S2_BASE_SIZE = 128;

enum class DataLayout : uint32_t {
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
};

DataLayout ParseQueryLayout(const std::string &layout)
{
    if (layout == "BSND") {
        return DataLayout::BSND;
    }
    if (layout == "TND") {
        return DataLayout::TND;
    }
    throw std::runtime_error("QuantLightningIndexer: layout_query only supports BSND or TND.");
}

DataLayout ParseKeyLayout(const std::string &layout)
{
    if (layout == "BSND") {
        return DataLayout::BSND;
    }
    if (layout == "TND") {
        return DataLayout::TND;
    }
    if (layout == "PA_BSND" || layout == "PA_BBND") {
        return DataLayout::PA_BSND;
    }
    throw std::runtime_error("QuantLightningIndexer: layout_key only supports BSND, TND, PA_BSND or PA_BBND.");
}

bool IsValidGSize950(uint32_t gSize)
{
    return gSize == G_SIZE_LIMIT ||
           gSize == G_SIZE_LIMIT_32_950 ||
           gSize == G_SIZE_LIMIT_950 ||
           gSize == G_SIZE_LIMIT_16_950 ||
           gSize == G_SIZE_LIMIT_8_950;
}

uint32_t ToMegaLayout(DataLayout layout)
{
    return static_cast<uint32_t>(layout);
}

std::vector<int64_t> GetActualSeqAttr(const OpAttributes &attrs,
                                      const std::string &primaryName,
                                      const std::string &fallbackName)
{
    auto values = attrs.get<std::vector<int64_t>>(primaryName, {});
    if (values.empty() && !fallbackName.empty()) {
        values = attrs.get<std::vector<int64_t>>(fallbackName, {});
    }
    return values;
}

void FillActualSeq(uint32_t *dst,
                   uint32_t &dstNum,
                   const std::vector<int64_t> &values,
                   uint32_t batchSize,
                   uint32_t defaultSeqLen,
                   const char *name)
{
    if (batchSize > Mega::QLI_MAX_BATCH_SIZE) {
        throw std::runtime_error(std::string("QuantLightningIndexer: batch size exceeds QLI_MAX_BATCH_SIZE for ") +
                                 name + ".");
    }
    if (!values.empty() && values.size() != batchSize) {
        throw std::runtime_error(std::string("QuantLightningIndexer: ") + name + " size must equal batch size.");
    }

    dstNum = batchSize;
    for (uint32_t i = 0; i < batchSize; ++i) {
        int64_t seqLen = values.empty() ? static_cast<int64_t>(defaultSeqLen) : values[i];
        if (seqLen < 0 || seqLen > static_cast<int64_t>(defaultSeqLen)) {
            throw std::runtime_error(std::string("QuantLightningIndexer: ") + name +
                                     " values must be in [0, default seq len].");
        }
        dst[i] = static_cast<uint32_t>(seqLen);
    }
}

} // namespace

std::vector<blade::TileSize> QuantLightningIndexerTilingFunc(
    const OpTilingContext &ctx,
    Mega::QuantLightningIndexerTilingData &tilingData)
{
    const auto &queryShape = ctx.inputs[IDX_QUERY].shape;
    const auto &keyShape = ctx.inputs[IDX_KEY].shape;
    const auto &weightsShape = ctx.inputs[IDX_WEIGHTS].shape;
    const auto &queryScaleShape = ctx.inputs[IDX_QUERY_DEQUANT_SCALE].shape;
    const auto &keyScaleShape = ctx.inputs[IDX_KEY_DEQUANT_SCALE].shape;
    const auto &actualSeqQShape = ctx.inputs[IDX_ACTUAL_SEQ_LENGTHS_QUERY].shape;
    const auto &actualSeqKShape = ctx.inputs[IDX_ACTUAL_SEQ_LENGTHS_KEY].shape;
    const auto &blockTableShape = ctx.inputs[IDX_BLOCK_TABLE].shape;

    std::string queryLayoutStr = ctx.attrs.get<std::string>("layout_query", "BSND");
    std::string keyLayoutStr = ctx.attrs.get<std::string>("layout_key", "BSND");

    uint32_t sparseCount = static_cast<uint32_t>(ctx.attrs.get<int64_t>("sparse_count", 2048));
    uint32_t sparseMode = static_cast<uint32_t>(ctx.attrs.get<int64_t>("sparse_mode", 3));
    uint32_t queryQuantMode = static_cast<uint32_t>(ctx.attrs.get<int64_t>("query_quant_mode", 0));
    uint32_t keyQuantMode = static_cast<uint32_t>(ctx.attrs.get<int64_t>("key_quant_mode", 0));
    uint32_t keyStride0 = static_cast<uint32_t>(ctx.attrs.get<int64_t>("key_stride0", 0));
    uint32_t keyDequantScaleStride0 =
        static_cast<uint32_t>(ctx.attrs.get<int64_t>("key_dequant_scale_stride0", 0));
    bool isAscend950 = static_cast<bool>(ctx.attrs.get<int64_t>("is_ascend_950", 1));
    
    uint32_t defaultQkDtype = isAscend950
        ? Mega::QLI_DTYPE_FLOAT8_E4M3FN
        : Mega::QLI_DTYPE_INT8;

    uint32_t defaultWeightsDtype = isAscend950
        ? Mega::QLI_DTYPE_BFLOAT16
        : Mega::QLI_DTYPE_FLOAT16;

    uint32_t defaultScaleDtype = isAscend950
        ? Mega::QLI_DTYPE_FLOAT32
        : Mega::QLI_DTYPE_FLOAT16;

    uint32_t qkDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("qk_dtype", defaultQkDtype));

    uint32_t weightsDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("weights_dtype", defaultWeightsDtype));

    uint32_t scaleDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("scale_dtype", defaultScaleDtype));

    auto actualSeqQAttr = GetActualSeqAttr(ctx.attrs, "actual_seq_lengths_query", "seq_lengths_query");
    if (actualSeqQAttr.empty()) {
        actualSeqQAttr = ctx.attrs.get<std::vector<int64_t>>("seq_lengths", {});
    }
    auto actualSeqKAttr = GetActualSeqAttr(ctx.attrs, "actual_seq_lengths_key", "seq_lengths_key");

    if (queryQuantMode != 0 || keyQuantMode != 0) {
        throw std::runtime_error("QuantLightningIndexer: query_quant_mode/key_quant_mode only support 0.");
    }
    if (sparseCount == 0 || sparseCount > SPARSE_LIMIT) {
        throw std::runtime_error("QuantLightningIndexer: sparse_count must be in [1, 2048].");
    }
    if (qkDtype == Mega::QLI_DTYPE_HIFLOAT8 && sparseCount != SPARSE_LIMIT) {
        throw std::runtime_error("QuantLightningIndexer: HIFLOAT8 requires sparse_count == 2048.");
    }
    if (sparseMode != 0 && sparseMode != 3) {
        throw std::runtime_error("QuantLightningIndexer: sparse_mode only supports 0 or 3.");
    }
    DataLayout qLayout = ParseQueryLayout(queryLayoutStr);
    DataLayout kLayout = ParseKeyLayout(keyLayoutStr);

    uint32_t bSize = 0;
    uint32_t tSize = 0;
    uint32_t s1Size = 0;
    uint32_t n1Size = 0;
    uint32_t headDim = 0;

    //Q支持BNSD，K支持BNSD和PA_BSND
    if (qLayout != DataLayout::BSND ||
        (kLayout != DataLayout::BSND && kLayout != DataLayout::PA_BSND)) {
        throw std::runtime_error(
            "QuantLightningIndexer MK supports BSND query with BSND or PA_BSND key.");
    }

    if (qLayout == DataLayout::BSND) {
        if (queryShape.size() != 4) {
            throw std::runtime_error("QuantLightningIndexer: BSND query must be [B, Q_S, Q_N, D].");
        }
        bSize = static_cast<uint32_t>(queryShape[0]);
        s1Size = static_cast<uint32_t>(queryShape[1]);
        n1Size = static_cast<uint32_t>(queryShape[2]);
        headDim = static_cast<uint32_t>(queryShape[3]);
        tSize = bSize * s1Size;
    } else {
        if (queryShape.size() != 3) {
            throw std::runtime_error("QuantLightningIndexer: TND query must be [Q_T, Q_N, D].");
        }
        if (actualSeqQShape.size() != 1) {
            throw std::runtime_error("QuantLightningIndexer: TND query requires actual_seq_lengths_query [B].");
        }
        tSize = static_cast<uint32_t>(queryShape[0]);
        bSize = static_cast<uint32_t>(actualSeqQShape[0]);
        s1Size = 0;
        n1Size = static_cast<uint32_t>(queryShape[1]);
        headDim = static_cast<uint32_t>(queryShape[2]);
    }

    if (s1Size == 0) {
        throw std::runtime_error("QuantLightningIndexer MK fixed-S1 path requires query S1 > 0.");
    }
    if (actualSeqQShape.size() != 1 || static_cast<uint32_t>(actualSeqQShape[0]) != bSize) {
        throw std::runtime_error(
            "QuantLightningIndexer MK fixed-S1 path requires actual_seq_lengths_query shape [B].");
    }

    if (headDim != HEAD_DIM_LIMIT) {
        throw std::runtime_error("QuantLightningIndexer: head_dim only supports 128.");
    }

    uint32_t n2Size = 0;
    uint32_t s2Size = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;

    if (kLayout == DataLayout::TND) {
        if (keyShape.size() != 3) {
            throw std::runtime_error("QuantLightningIndexer: TND key must be [K_T, K_N, D].");
        }
        if (actualSeqKShape.size() != 1) {
            throw std::runtime_error("QuantLightningIndexer: TND key requires actual_seq_lengths_key [B].");
        }
        n2Size = static_cast<uint32_t>(keyShape[1]);
        s2Size = static_cast<uint32_t>(keyShape[0]);
    } else if (kLayout == DataLayout::PA_BSND) {
        if (keyShape.size() != 4) {
            throw std::runtime_error("QuantLightningIndexer: PA key must be [block_num, block_size, K_N, D].");
        }
        if (actualSeqKShape.size() != 1) {
            throw std::runtime_error("QuantLightningIndexer: PA key requires actual_seq_lengths_key [B].");
        }
        if (blockTableShape.size() != 2 ||
            static_cast<uint32_t>(blockTableShape[0]) != bSize) {
            throw std::runtime_error("QuantLightningIndexer: PA key requires block_table [B, maxBlockNumPerBatch].");
        }
        if (keyShape[0] <= 0 || blockTableShape[1] <= 0) {
            throw std::runtime_error(
                "QuantLightningIndexer: PA key block count and max blocks per batch must be positive.");
        }

        blockSize = static_cast<uint32_t>(keyShape[1]);
        if (blockSize == 0 || blockSize > BLOCK_SIZE_LIMIT || blockSize % BLOCK_SIZE_FACTOR != 0) {
            throw std::runtime_error("QuantLightningIndexer: blockSize must be multiple of 16 and in (0, 1024].");
        }

        n2Size = static_cast<uint32_t>(keyShape[2]);
        maxBlockNumPerBatch = static_cast<uint32_t>(blockTableShape[1]);
        s2Size = maxBlockNumPerBatch * blockSize;
    } else {
        if (keyShape.size() != 4) {
            throw std::runtime_error("QuantLightningIndexer: BSND key must be [B, K_S, K_N, D].");
        }
        n2Size = static_cast<uint32_t>(keyShape[2]);
        s2Size = static_cast<uint32_t>(keyShape[1]);
        if (static_cast<uint32_t>(keyShape[0]) != bSize) {
            throw std::runtime_error("QuantLightningIndexer: BSND query/key batch sizes must match.");
        }
    }

    if (keyShape[3] != static_cast<int64_t>(headDim)) {
        throw std::runtime_error("QuantLightningIndexer: query/key head dimensions must match.");
    }
    if (n2Size != 1) {
        throw std::runtime_error("QuantLightningIndexer: K_N only supports 1.");
    }
    if (actualSeqKShape.size() != 1 || static_cast<uint32_t>(actualSeqKShape[0]) != bSize) {
        throw std::runtime_error(
            "QuantLightningIndexer MK fixed-S1 path requires actual_seq_lengths_key shape [B].");
    }
    if (n1Size % n2Size != 0) {
        throw std::runtime_error("QuantLightningIndexer: Q_N must be divisible by K_N.");
    }

    uint32_t gSize = n1Size / n2Size;
    if (isAscend950) {
        if (!IsValidGSize950(gSize)) {
            throw std::runtime_error("QuantLightningIndexer: Ascend 950 supports gSize in {8, 16, 24, 32, 64}.");
        }
    } else {
        if (gSize != G_SIZE_LIMIT) {
            throw std::runtime_error("QuantLightningIndexer: non-950 target only supports gSize == 64.");
        }
    }

    if (weightsShape.size() != 3 || queryScaleShape.size() != 3 ||
        weightsShape[0] != static_cast<int64_t>(bSize) ||
        weightsShape[1] != static_cast<int64_t>(s1Size) ||
        weightsShape[2] != static_cast<int64_t>(n1Size) ||
        queryScaleShape != weightsShape) {
        throw std::runtime_error(
            "QuantLightningIndexer: weights/query_dequant_scale must be [B, Q_S, Q_N].");
    }
    if (kLayout == DataLayout::PA_BSND) {
        if (keyScaleShape.size() != 3 ||
            keyScaleShape[0] != keyShape[0] ||
            keyScaleShape[1] != keyShape[1] ||
            keyScaleShape[2] != keyShape[2]) {
            throw std::runtime_error(
                "QuantLightningIndexer: PA key_dequant_scale must be [block_num, block_size, K_N].");
        }
        if (keyStride0 == 0) {
            keyStride0 = blockSize * n2Size * headDim;
        }
        if (keyDequantScaleStride0 == 0) {
            keyDequantScaleStride0 = blockSize * n2Size;
        }
    } else if (keyScaleShape.size() != 3 ||
               keyScaleShape[0] != static_cast<int64_t>(bSize) ||
               keyScaleShape[1] != static_cast<int64_t>(s2Size) ||
               keyScaleShape[2] != static_cast<int64_t>(n2Size)) {
        throw std::runtime_error(
            "QuantLightningIndexer: BSND key_dequant_scale must be [B, K_S, K_N].");
    }

    tilingData.bSize = bSize;
    tilingData.tSize = tSize;
    tilingData.n2Size = n2Size;
    tilingData.gSize = gSize;
    tilingData.s1Size = s1Size;
    tilingData.s2Size = s2Size;
    tilingData.sparseCount = sparseCount;
    tilingData.keyStride0 = keyStride0;
    tilingData.keyDequantScaleStride0 = keyDequantScaleStride0;
    tilingData.usedCoreNum = 1;
    tilingData.blockSize = blockSize;
    tilingData.maxBlockNumPerBatch = maxBlockNumPerBatch;
    tilingData.sparseMode = sparseMode;
    tilingData.queryLayout = ToMegaLayout(qLayout);
    tilingData.keyLayout = ToMegaLayout(kLayout);

    uint32_t s1BaseSize = S1_BASE_SIZE;
    uint32_t mBaseSize = S1_BASE_SIZE * gSize;
    if (tSize <= 64) {
        s1BaseSize /= 2;
        mBaseSize /= 2;
    }
    tilingData.mkTileMode = Mega::QLI_MK_TILE_B_GS1;
    tilingData.s1BaseSize = s1BaseSize;
    tilingData.s2BaseSize = S2_BASE_SIZE;
    tilingData.mBaseSize = mBaseSize;
    tilingData.actualSeqQIsPrefix = 0;
    tilingData.actualSeqKIsPrefix = 0;
    FillActualSeq(tilingData.actualSeqQ, tilingData.actualSeqQNum,
                  actualSeqQAttr, bSize, s1Size, "actual_seq_lengths_query");
    FillActualSeq(tilingData.actualSeqK, tilingData.actualSeqKNum,
                  actualSeqKAttr, bSize, s2Size, "actual_seq_lengths_key");

    // Runtime length tensors are authoritative.  The embedded values above
    // are only used by legacy callers that provide null tensor addresses, so
    // do not require static attributes to match the fixed S1 allocation.
    uint32_t s1TileNum = (s1Size + s1BaseSize - 1) / s1BaseSize;
    uint64_t totalTileNum = static_cast<uint64_t>(bSize) * s1TileNum * n2Size;
    if (totalTileNum > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error(
            "QuantLightningIndexer MK tile count exceeds the uint16_t tileNum interface limit.");
    }
    tilingData.totalTileNum = static_cast<uint32_t>(totalTileNum);

    tilingData.queryDtype = qkDtype;
    tilingData.keyDtype = qkDtype;
    tilingData.weightsDtype = weightsDtype;
    tilingData.queryScaleDtype = scaleDtype;
    tilingData.keyScaleDtype = scaleDtype;
    tilingData.outputDtype = Mega::QLI_DTYPE_INT32;

    return {blade::TileSize{"sparse_indices", std::vector<int64_t>{
        1,
        static_cast<int64_t>(s1BaseSize),
        1,
        static_cast<int64_t>(sparseCount)}}};
}

} // namespace mk::operators

MK_DEFINE_OP(quant_lightning_indexer,
    Mega::QuantLightningIndexerTilingData,
    mk::operators::defineQuantLightningIndexerSchema,
    mk::operators::QuantLightningIndexerTilingFunc,
    {
        "quant_lightning_indexer",
        "quant_lightning_indexer",
        "./operators/quant_lightning_indexer/kernel/quant_lightning_indexer.cpp",
        blade::TileOpTypeMix,
    }
);
