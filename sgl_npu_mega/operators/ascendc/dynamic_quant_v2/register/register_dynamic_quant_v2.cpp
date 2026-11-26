#include "register_dynamic_quant_v2.h"
#include "dynamic_quant_v2_tiling_data.h"
#include "blade.h"
#include "pk_launch.h"
#include "../../common/fp8_conversion.h"

#include <vector>
#include <algorithm>

namespace TileOps {

// ---- UB / alignment constants ---------------------------------------------
static constexpr uint32_t UB_SIZE = 192 * 1024;
static constexpr uint32_t UB_RESERVED = 1024;
static constexpr uint32_t ALIGN_BYTES = 32;
static constexpr uint32_t ALIGN_ELEM = ALIGN_BYTES / sizeof(uint16_t); // 16

static constexpr uint32_t FP32_PER_ELEM = sizeof(float);    // 4
static constexpr uint32_t BF16_PER_ELEM = sizeof(uint16_t); // 2
static constexpr uint32_t FP8_PER_ELEM = sizeof(uint8_t);   // 1

// ---- Per-row UB cost estimation -------------------------------------------
// Kernel allocates (per multiRowNum rows):
//   inQue  (x2): 2 * multiRowNum * alignedD * BF16
//   outQue (x2): 2 * multiRowNum * D      * FP8
//   castBuf:     1 * multiRowNum * alignedD * FP32
//   workBuf:     1 * multiRowNum * alignedD * FP32
// Per-row: 4*alignedD*BF16 + 2*D*FP8 + 2*alignedD*FP32
// UB per element accounting for double-buffering (matching kernel's BUFFER_NUM=2):
//   inQue  (x2 BF16): 4 bytes per aligned element of input
//   outQue (x2 FP8):  2 bytes per element of output
//   castBuf + workBuf: 8 bytes per aligned element (2x FP32, single-buffered each)
static constexpr uint32_t UB_PER_ELEM_BF16 = 4; // 2 buffers x 2 bytes
static constexpr uint32_t UB_PER_ELEM_FP8 = 2;  // 2 buffers x 1 byte
static constexpr uint32_t UB_PER_ELEM_FP32 = 8; // (1+1) buffers x 4 bytes

static uint32_t AlignedD(uint32_t D) {
    return (D + ALIGN_ELEM - 1) / ALIGN_ELEM * ALIGN_ELEM;
}

std::vector<blade::TileSize> DynamicQuantV2Tiling(const blade::OpTilingContext &ctx,
    DynamicQuantV2TilingData &tilingData) {
    // ---- Read attributes ---------------------------------------------------
    int64_t isSym = ctx.attrs.get<int64_t>("is_symmetrical", 0);

    // ---- Read shape --------------------------------------------------------
    auto xShape = ctx.inputs[0].shape;
    if (xShape.size() < 2)
        return {};

    int64_t M = 1;
    for (size_t i = 0; i + 1 < xShape.size(); ++i)
        M *= xShape[i];
    int64_t D = xShape.back();
    if (M <= 0 || D <= 0)
        return {};

    uint32_t totalRows = static_cast<uint32_t>(M);
    uint32_t rowLen = static_cast<uint32_t>(D);
    uint32_t alignedD = AlignedD(rowLen);

    // ---- Core assignment ---------------------------------------------------
    constexpr uint32_t MAX_CORES = 24;
    uint32_t coreNum = std::min(MAX_CORES, totalRows);
    if (coreNum == 0)
        coreNum = 1;

    uint32_t rowPerTailCore = totalRows / coreNum;
    uint32_t headCoreNum = totalRows % coreNum;
    uint32_t rowPerHeadCore = (headCoreNum > 0) ? rowPerTailCore + 1 : rowPerTailCore;

    // ---- Multi-row UB packing ----------------------------------------------
    // Estimate UB cost per row: 2*alignedD*BF16 + 1*alignedD*FP32 + 1*D*FP8
    // (double-buffer inBuf + castBuf/workBuf + outBuf)
    uint64_t ubPerRow = UB_PER_ELEM_BF16 * alignedD + UB_PER_ELEM_FP8 * rowLen + UB_PER_ELEM_FP32 * alignedD;
    uint64_t availUb = UB_SIZE - UB_RESERVED;
    uint32_t ubMultiRow = static_cast<uint32_t>(availUb / ubPerRow);
    if (ubMultiRow == 0)
        ubMultiRow = 1;

    constexpr uint32_t MAX_MULTI_ROW = 1; // single-row for stability, optimize later
    uint32_t multiRowHead = std::min({MAX_MULTI_ROW, ubMultiRow, rowPerHeadCore});
    uint32_t multiRowTail = std::min({MAX_MULTI_ROW, ubMultiRow, rowPerTailCore});

    // ---- Populate tiling data ----------------------------------------------
    tilingData.coreNum = coreNum;
    tilingData.rowLen = rowLen;
    tilingData.headCoreNum = headCoreNum;
    tilingData.rowPerHeadCore = rowPerHeadCore;
    tilingData.rowPerTailCore = rowPerTailCore;
    tilingData.multiRowNumHeadCore = multiRowHead;
    tilingData.multiRowNumTailCore = multiRowTail;
    tilingData.totalRows = totalRows;
    tilingData.ubSize = UB_SIZE;
    tilingData.isSymmetrical = static_cast<uint32_t>(isSym);
    tilingData.dtypeMax = fp8::FP8_E4M3_MAX_VALUE;
    tilingData.dtypeMin = fp8::FP8_E4M3_MIN_VALUE;

    // ---- Build TileSize vector ---------------------------------------------
    // Non-uniform splits: head cores get rowPerHeadCore rows, tail cores get rowPerTailCore
    std::vector<int64_t> rowSplits;
    rowSplits.reserve(coreNum);
    for (uint32_t i = 0; i < coreNum; ++i) {
        rowSplits.push_back(static_cast<int64_t>(
            (i < headCoreNum) ? rowPerHeadCore : rowPerTailCore));
    }

    return {
        blade::TileSize{"y", std::vector<std::vector<int64_t>>{rowSplits, {static_cast<int64_t>(rowLen)}}},
        blade::TileSize{"scale", std::vector<std::vector<int64_t>>{rowSplits}},
        blade::TileSize{"offset", std::vector<std::vector<int64_t>>{rowSplits}},
    };
}

} // namespace TileOps

extern "C" {
__attribute__((weak)) void *__dso_handle = nullptr;
}

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineDynamicQuantV2Schema() {
    using namespace blade;
    auto op = schemaBuilder("dynamic_quant_v2").inputs("x").outputs("y", "scale", "offset");
    op.output("y").dtype(DType::FP8_E4M3).layout(LayoutTag::RowMajor).shape({dim("x", 0), dim("x", 1)}).poolHint(MemoryPool::Recyclable);
    op.output("scale").dtype(DType::F32).layout(LayoutTag::RowMajor).shape({dim("x", 0)}).poolHint(MemoryPool::Recyclable);
    op.output("offset").dtype(DType::F32).layout(LayoutTag::RowMajor).shape({dim("x", 0)}).poolHint(MemoryPool::Recyclable);
    op.outputTile("y")
        .tileDims("m", "n")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.outputTile("scale")
        .tileDims("m")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.outputTile("offset")
        .tileDims("m")
        .reads("x", {axismap::dim("m"), axismap::all()});
    op.inlineSync();
    return op;
}

} // namespace mk::operators

MK_DEFINE_OP(dynamic_quant_v2,
    TileOps::DynamicQuantV2TilingData,
    mk::operators::defineDynamicQuantV2Schema,
    TileOps::DynamicQuantV2Tiling,
    {
        "tiled_dynamic_quant_v2_mk",
        "dynamic_quant_v2",
        "./operators/dynamic_quant_v2/op_kernel/dynamic_quant_v2.cpp",
        blade::TileOpTypeVector,
    });
