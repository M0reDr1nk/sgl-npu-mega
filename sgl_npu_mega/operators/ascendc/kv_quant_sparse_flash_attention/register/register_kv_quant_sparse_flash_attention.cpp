#include "register_kv_quant_sparse_flash_attention.h"
#include "op_host/kv_quant_sparse_flash_attention_tiling_data.h"
#include "blade.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace mk::operators {

using namespace blade;
blade::SchemaBuilder defineKvQuantSparseFlashAttentionSchema()
{
    using namespace blade;

    auto op = schemaBuilder("kv_quant_sparse_flash_attention")
                  .inputs("query",
                          "key",
                          "value",
                          "sparse_indices",
                          "block_table",
                          "actual_seq_lengths_query",
                          "actual_seq_lengths_kv")
                  .outputs("attention_out");
    op.workspace("workspace").like(op.input("key")).shape({cst(1)}).dtype(DType::U8).poolHint(MemoryPool::Recyclable);
    op.output("attention_out")
        .like(op.input("query"))
        .shape({dim("query", 0), dim("query", 1), dim("query", 2), cst(512)})
        .poolHint(MemoryPool::Recyclable);
    op.outputTile("attention_out")
        .tileDims("b", "s1", "n1", "d")
        .reads("query", {axismap::all(), axismap::all(), axismap::all(), axismap::all()})
        .reads("key", {axismap::all(), axismap::all(), axismap::all(), axismap::all()})
        .reads("value", {axismap::all(), axismap::all(), axismap::all(), axismap::all()})
        .reads("sparse_indices", {axismap::dim("b"), axismap::dim("s1"), axismap::all(), axismap::all()})
        .reads("block_table", {axismap::dim("b"), axismap::all()})
        .reads("actual_seq_lengths_query", {axismap::dim("b")})
        .reads("actual_seq_lengths_kv", {axismap::dim("b")});
    op.inlineSync();
    return op;
}

namespace {

constexpr uint32_t IDX_QUERY = 0;
constexpr uint32_t IDX_KEY = 1;
constexpr uint32_t IDX_VALUE = 2;
constexpr uint32_t IDX_SPARSE_INDICES = 3;
constexpr uint32_t IDX_BLOCK_TABLE = 4;
constexpr uint32_t IDX_ACTUAL_SEQ_Q = 5;
constexpr uint32_t IDX_ACTUAL_SEQ_KV = 6;
constexpr uint32_t IDX_OUTPUT_DIM_SHAPE = 7;

constexpr uint32_t QUERY_D = 576;
constexpr uint32_t OUTPUT_D = 512;
constexpr uint32_t KEY_PACKED_D = 656;
constexpr uint32_t MAX_HEADS_PER_TILE = 64;
constexpr uint32_t HIFLOAT8_SPARSE_COUNT = 2048;

bool IsSupportedHeadNum(uint32_t n)
{
    constexpr uint32_t supported[] = {1, 2, 4, 8, 16, 32, 48, 64, 128};
    for (uint32_t value : supported) {
        if (n == value) {
            return true;
        }
    }
    return false;
}

uint32_t ParseKeyLayout(const std::string &layout)
{
    if (layout == "BSND") {
        return Mega::QSFA_LAYOUT_BSND;
    }
    if (layout == "PA_BSND" || layout == "PA_BBND") {
        return Mega::QSFA_LAYOUT_PA_BSND;
    }
    throw std::runtime_error(
        "KvQuantSparseFlashAttention MK decode/target-verification path supports BSND or PA_BSND key layout.");
}

// Experimental host-only control, read when the graph is built. Zero/unset
// preserves the existing layout; captured graphs retain their original tiles.
uint32_t SelectHeadsPerTile(uint32_t headNum)
{
    const char *value = std::getenv("MK_SFA_HEADS_PER_TILE");
    uint32_t limit = 0;
    if (value != nullptr) {
        if (*value == '\0') {
            throw std::invalid_argument(
                "MK_SFA_HEADS_PER_TILE must be 0 or a power of two in [1, 64].");
        }
        for (const char *p = value; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                throw std::invalid_argument(
                    "MK_SFA_HEADS_PER_TILE must be 0 or a power of two in [1, 64].");
            }
            limit = limit * 10 + static_cast<uint32_t>(*p - '0');
            if (limit > MAX_HEADS_PER_TILE) {
                throw std::invalid_argument(
                    "MK_SFA_HEADS_PER_TILE must be 0 or a power of two in [1, 64].");
            }
        }
        if (limit != 0 && (limit & (limit - 1)) != 0) {
            throw std::invalid_argument(
                "MK_SFA_HEADS_PER_TILE must be 0 or a power of two in [1, 64].");
        }
    }
    const uint32_t headsPerTile = std::min(
        headNum, limit == 0 ? MAX_HEADS_PER_TILE : limit);
    // BuildDecodeTileParams requires a complete head group. Do not produce
    // a final partial group whose device invocation would return unwritten.
    if (headNum % headsPerTile != 0) {
        throw std::invalid_argument(
            "MK_SFA_HEADS_PER_TILE must divide the query head count after clamping.");
    }
    return headsPerTile;
}

} // namespace

std::vector<blade::TileSize> KvQuantSparseFlashAttentionTilingFunc(
    const OpTilingContext &ctx,
    Mega::KvQuantSparseFlashAttentionTilingDataMla &tiling)
{
    const auto &queryShape = ctx.inputs[IDX_QUERY].shape;
    const auto &keyShape = ctx.inputs[IDX_KEY].shape;
    const auto &valueShape = ctx.inputs[IDX_VALUE].shape;
    const auto &sparseShape = ctx.inputs[IDX_SPARSE_INDICES].shape;
    const auto &blockTableShape = ctx.inputs[IDX_BLOCK_TABLE].shape;
    const auto &actualQShape = ctx.inputs[IDX_ACTUAL_SEQ_Q].shape;
    const auto &actualKvShape = ctx.inputs[IDX_ACTUAL_SEQ_KV].shape;
    // const auto &outputDimShape = ctx.inputs[IDX_OUTPUT_DIM_SHAPE].shape;

    const std::string queryLayout = ctx.attrs.get<std::string>("layout_query", "BSND");
    const std::string keyLayoutString = ctx.attrs.get<std::string>("layout_kv", "BSND");
    const uint32_t keyLayout = ParseKeyLayout(keyLayoutString);

    if (queryLayout != "BSND") {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention MK supports BSND query layout for decode/target verification.");
    }
    if (queryShape.size() != 4 || queryShape[1] <= 0 || queryShape[3] != QUERY_D) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention MK requires query [B, S1, N1, 576] with S1 > 0.");
    }

    const uint32_t batchSize = static_cast<uint32_t>(queryShape[0]);
    const uint32_t qSeqSize = static_cast<uint32_t>(queryShape[1]);
    const uint32_t headNum = static_cast<uint32_t>(queryShape[2]);
    if (batchSize == 0 || !IsSupportedHeadNum(headNum)) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention requires B > 0 and N1 in {1,2,4,8,16,32,48,64,128}.");
    }

    if (keyShape.size() != 4 || keyShape[2] != 1 || keyShape[3] != KEY_PACKED_D) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention requires key [..., S2, 1, 656].");
    }

    uint32_t seqSize = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    if (keyLayout == Mega::QSFA_LAYOUT_BSND) {
        if (static_cast<uint32_t>(keyShape[0]) != batchSize) {
            throw std::runtime_error("KvQuantSparseFlashAttention query/key batch sizes must match.");
        }
        seqSize = static_cast<uint32_t>(keyShape[1]);
    } else {
        if (blockTableShape.size() != 2 ||
            static_cast<uint32_t>(blockTableShape[0]) != batchSize) {
            throw std::runtime_error(
                "KvQuantSparseFlashAttention PA_BSND requires block_table [B, max_blocks].");
        }
        blockSize = static_cast<uint32_t>(keyShape[1]);
        if (blockSize == 0 || blockSize > 1024 || blockSize % 16 != 0) {
            throw std::runtime_error(
                "KvQuantSparseFlashAttention PA block_size must be a multiple of 16 in [16, 1024].");
        }
        maxBlockNumPerBatch = static_cast<uint32_t>(blockTableShape[1]);
        seqSize = blockSize * maxBlockNumPerBatch;
    }
    if (seqSize == 0) {
        throw std::runtime_error("KvQuantSparseFlashAttention key sequence capacity must be positive.");
    }

    if (valueShape.size() != 4) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention value must be a 4D tensor (reserved in MLA absorb mode).");
    }
    // [B, S1, N_k, K], with N_k == 1 for the supported MLA path.
    if (sparseShape.size() != 4 ||
        static_cast<uint32_t>(sparseShape[0]) != batchSize ||
        static_cast<uint32_t>(sparseShape[1]) != qSeqSize ||
        sparseShape[2] != 1 || sparseShape[3] <= 0) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention requires sparse_indices [B, S1, 1, sparse_count] matching query S1.");
    }
    if (actualQShape.size() != 1 || actualKvShape.size() != 1 ||
        static_cast<uint32_t>(actualQShape[0]) != batchSize ||
        static_cast<uint32_t>(actualKvShape[0]) != batchSize) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention requires both actual sequence inputs shaped [B].");
    }

    const uint32_t sparseCount = static_cast<uint32_t>(sparseShape[3]);
    const int64_t sparseMode = ctx.attrs.get<int64_t>("sparse_mode", 0);
    if (sparseMode != 0 && sparseMode != 3) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention sparse_mode only supports 0 or 3.");
    }
    const uint32_t queryDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("query_dtype", Mega::QSFA_DTYPE_BFLOAT16));
    const uint32_t keyDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("key_dtype", Mega::QSFA_DTYPE_FLOAT8_E4M3FN));
    const uint32_t outputDtype = static_cast<uint32_t>(
        ctx.attrs.get<int64_t>("output_dtype", queryDtype));

    if ((queryDtype != Mega::QSFA_DTYPE_FLOAT16 && queryDtype != Mega::QSFA_DTYPE_BFLOAT16) ||
        outputDtype != queryDtype) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention query/output must use the same FP16 or BF16 dtype.");
    }
    if (keyDtype != Mega::QSFA_DTYPE_FLOAT8_E4M3FN &&
        keyDtype != Mega::QSFA_DTYPE_HIFLOAT8 &&
        keyDtype != Mega::QSFA_DTYPE_INT8) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention arch35 key supports FP8_E4M3FN, HIFLOAT8 or INT8.");
    }
    if (keyDtype == Mega::QSFA_DTYPE_HIFLOAT8 && sparseCount != HIFLOAT8_SPARSE_COUNT) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention HIFLOAT8 requires sparse_count == 2048.");
    }

    if (ctx.attrs.get<int64_t>("is_ascend_950", 1) == 0 ||
        ctx.attrs.get<int64_t>("attention_mode", 2) != 2 ||
        ctx.attrs.get<int64_t>("key_quant_mode", 2) != 2 ||
        ctx.attrs.get<int64_t>("value_quant_mode", 2) != 2 ||
        ctx.attrs.get<int64_t>("quant_scale_repo_mode", 1) != 1 ||
        ctx.attrs.get<int64_t>("tile_size", 128) != 128 ||
        ctx.attrs.get<int64_t>("rope_head_dim", 64) != 64 ||
        ctx.attrs.get<int64_t>("sparse_block_size", 1) != 1) {
        throw std::runtime_error(
            "KvQuantSparseFlashAttention MK only supports Ascend950 MLA-absorb decode/target verification, combine scales, tile128 and token-wise sparse mode.");
    }

    const uint32_t headsPerTile = SelectHeadsPerTile(headNum);
    const uint32_t headTilesPerBatch = (headNum + headsPerTile - 1) / headsPerTile;

    tiling.baseParams.batchSize = 1;
    tiling.baseParams.seqSize = seqSize;
    tiling.baseParams.qSeqSize = 1;
    tiling.baseParams.blockSize = blockSize;
    tiling.baseParams.maxBlockNumPerBatch = maxBlockNumPerBatch;
    tiling.baseParams.actualLenDimsQ = 1;
    tiling.baseParams.actualLenDimsKV = 1;
    // OpAttributes stores floating-point attributes as double. Convert only
    // after reading so get<T>() matches the exact std::variant alternative.
    tiling.baseParams.scaleValue =
        static_cast<float>(ctx.attrs.get<double>("scale_value", 1.0));
    tiling.baseParams.nNumOfQInOneGroup = headsPerTile;
    tiling.baseParams.outputLayout = Mega::QSFA_LAYOUT_BSND;
    tiling.baseParams.sparseMode = static_cast<uint32_t>(sparseMode);
    tiling.baseParams.sparseBlockSize = 1;
    tiling.baseParams.sparseBlockCount = sparseCount;
    tiling.baseParams.dSizeVInput = KEY_PACKED_D;
    tiling.baseParams.isActualLenDimsNull = 0;
    tiling.baseParams.isActualLenDimsKVNull = 0;
    tiling.singleCoreParams.usedCoreNum = 1;
    tiling.innerSplitParams.mBaseSize = headsPerTile;
    tiling.innerSplitParams.s2BaseSize = 128;

    tiling.queryDtype = queryDtype;
    tiling.keyDtype = keyDtype;
    tiling.outputDtype = outputDtype;
    tiling.queryLayout = Mega::QSFA_LAYOUT_BSND;
    tiling.keyLayout = keyLayout;
    tiling.originalHeadNum = headNum;
    tiling.headsPerTile = headsPerTile;
    tiling.headTilesPerBatch = headTilesPerBatch;
    const uint64_t totalTileNum = static_cast<uint64_t>(batchSize) * qSeqSize * headTilesPerBatch;
    if (totalTileNum > UINT32_MAX) {
        throw std::runtime_error("KvQuantSparseFlashAttention tile count exceeds uint32_t range.");
    }
    tiling.totalTileNum = static_cast<uint32_t>(totalTileNum);
    tiling.mkBatchSize = batchSize;
    tiling.mkDecodeOnly = 1;
    tiling.originalQSeqSize = qSeqSize;
    const bool contiguous = ctx.attrs.get<int64_t>("contiguous_indices", 0) == 1;
    if (contiguous && (batchSize != 1 || qSeqSize != 8 || headNum != 8 ||
        blockSize != 128 || sparseCount != 2048 || sparseMode != 3 ||
        keyLayout != Mega::QSFA_LAYOUT_PA_BSND ||
        keyDtype != Mega::QSFA_DTYPE_FLOAT8_E4M3FN || queryDtype != Mega::QSFA_DTYPE_BFLOAT16)) {
        throw std::runtime_error("Contiguous SFA indices require the A5 BS1 Q8 C8 layout.");
    }
    tiling.reserved1 = contiguous ? 1U : 0U;

    return {blade::TileSize{"attention_out", std::vector<int64_t>{
        1, 1, static_cast<int64_t>(headsPerTile), 512}}};
}

} // namespace mk::operators

MK_DEFINE_OP(kv_quant_sparse_flash_attention,
    Mega::KvQuantSparseFlashAttentionTilingDataMla,
    mk::operators::defineKvQuantSparseFlashAttentionSchema,
    mk::operators::KvQuantSparseFlashAttentionTilingFunc,
    {
        "kv_quant_sparse_flash_attention",
        "kv_quant_sparse_flash_attention",
        "./operators/kv_quant_sparse_flash_attention/register/op_kernel/kv_quant_sparse_flash_attention.cpp",
        blade::TileOpTypeMix,
    }
);
