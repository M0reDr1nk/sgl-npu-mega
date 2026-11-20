#ifndef ASCEND_OPS_QUANT_LIGHTNING_INDEXER_TILING_DATA_H
#define ASCEND_OPS_QUANT_LIGHTNING_INDEXER_TILING_DATA_H

#include <cstdint>

namespace Mega {

constexpr uint32_t QLI_MAX_BATCH_SIZE = 4096;

enum QuantLightningIndexerDType : uint32_t {
    QLI_DTYPE_UNKNOWN = 0,
    QLI_DTYPE_INT8 = 1,
    QLI_DTYPE_INT32 = 2,
    QLI_DTYPE_FLOAT16 = 3,
    QLI_DTYPE_BFLOAT16 = 4,
    QLI_DTYPE_FLOAT32 = 5,
    QLI_DTYPE_FLOAT8_E4M3FN = 6,
    QLI_DTYPE_HIFLOAT8 = 7,
};

enum QuantLightningIndexerLayout : uint32_t {
    QLI_LAYOUT_BSND = 0,
    QLI_LAYOUT_TND = 1,
    QLI_LAYOUT_PA_BSND = 2,
};

enum QuantLightningIndexerMkTileMode : uint32_t {
    // One MK tile owns one original arch35 no-LD task: (batch, gS1, n2).
    // MK forms the Cartesian product over output [B, S1, N2, K].
    QLI_MK_TILE_B_GS1 = 0,
    // One MK tile owns one base block in flattened order:
    // batch -> n2 -> gS1 -> s2.
    QLI_MK_TILE_B_N2_GS1_S2 = 1,
    // Legacy decode-only regular output tile: [1, 1, 1, sparseCount].
    QLI_MK_TILE_DECODE_FIXED = 2,
};

struct QuantLightningIndexerTilingData {
    // Batch size.
    // BSND: query.shape[0]
    // TND: actual_seq_lengths_query.shape[0]
    uint32_t bSize = 0;

    uint32_t tSize;

    // Key head number.
    // Original implementation currently requires n2Size == 1.
    uint32_t n2Size = 0;

    // Group size: query head number / key head number.
    // Non-950: 64.
    // 950: 64 or 24.
    uint32_t gSize = 0;

    // Query sequence length.
    // BSND: query.shape[1]
    // TND: original host tiling keeps this as 0.
    uint32_t s1Size = 0;

    // Key sequence length.
    // BSND key: key.shape[1]
    // TND key: key.shape[0]
    // PA key: block_table.shape[1] * blockSize
    uint32_t s2Size = 0;

    // TopK selected index count, attr sparse_count.
    uint32_t sparseCount = 0;

    uint32_t keyStride0;

    uint32_t keyDequantScaleStride0;

    // Compatibility field for the original kernel. MK owns core scheduling.
    uint32_t usedCoreNum = 1;

    // PA only: key cache block size.
    // PA key shape: [BlockNum, BlockSize, N2, D].
    // Non-PA keeps 0.
    uint32_t blockSize = 0;

    // PA only: block_table.shape[1].
    // Non-PA keeps 0.
    uint32_t maxBlockNumPerBatch = 0;

    // Attr sparse_mode.
    // Original implementation supports 0 and 3.
    uint32_t sparseMode = 3;

    // Input layouts, mirrored from attrs so device-side tile mapping does not
    // need string attrs.
    uint32_t queryLayout = QLI_LAYOUT_BSND;
    uint32_t keyLayout = QLI_LAYOUT_BSND;

    // Fixed-S1 MK mapping creates one output tile for each (batch, gS1, n2)
    // tuple. Key S2 remains an inner loop of the original arch35 kernel.
    uint32_t mkTileMode = QLI_MK_TILE_B_GS1;
    uint32_t s1BaseSize = 4;
    uint32_t s2BaseSize = 128;
    uint32_t mBaseSize = 0;
    uint32_t totalTileNum = 0;

    // Per-batch actual sequence lengths copied from OpAttributes.
    uint32_t actualSeqQNum = 0;
    uint32_t actualSeqKNum = 0;
    uint32_t actualSeqQIsPrefix = 0;
    uint32_t actualSeqKIsPrefix = 0;
    uint32_t actualSeqQ[QLI_MAX_BATCH_SIZE] = {};
    uint32_t actualSeqK[QLI_MAX_BATCH_SIZE] = {};

    // Reserved fields for ABI compatibility when extending tiling data.
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
    uint32_t reserved2 = 0;
    uint32_t reserved3 = 0;

    uint32_t queryDtype = QLI_DTYPE_UNKNOWN;
    uint32_t keyDtype = QLI_DTYPE_UNKNOWN;
    uint32_t weightsDtype = QLI_DTYPE_UNKNOWN;
    uint32_t queryScaleDtype = QLI_DTYPE_UNKNOWN;
    uint32_t keyScaleDtype = QLI_DTYPE_UNKNOWN;
    uint32_t outputDtype = QLI_DTYPE_INT32;
};

// Alias for shorter naming if register/kernel side uses LightningIndexerTilingData.
using LightningIndexerTilingData = QuantLightningIndexerTilingData;

}  // namespace Mega

#endif  // ASCEND_OPS_QUANT_LIGHTNING_INDEXER_TILING_DATA_H
