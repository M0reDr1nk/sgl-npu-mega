#pragma once
#include <cstdint>

namespace TileOps {

// Tiling data for per-token dynamic quantization (FP8 output).
// Field order follows dynamic_quant V1 convention where applicable.
struct DynamicQuantV2TilingData {
    // ---- Core assignment (same as V1) ----
    uint32_t coreNum;        // number of cores used
    uint32_t rowLen;         // D = elements per row (last dim)
    uint32_t headCoreNum;    // number of "head" cores (get one extra row)
    uint32_t rowPerHeadCore; // rows assigned to each head core
    uint32_t rowPerTailCore; // rows assigned to each tail core

    // ---- Multi-row UB packing (same as V1) ----
    uint32_t multiRowNumHeadCore; // rows per batch for head cores
    uint32_t multiRowNumTailCore; // rows per batch for tail cores

    // ---- Shape / platform info ----
    uint32_t totalRows; // M = total number of rows (replaces innerLoop*)
    uint32_t ubSize;    // total UB size in bytes (same as V1)

    // ---- Quantization mode ----
    uint32_t isSymmetrical; // 1 = symmetric, 0 = asymmetric
    float dtypeMax;         // max value of output dtype (448 for FP8_E4M3FN)
    float dtypeMin;         // min value of output dtype (-448 for FP8_E4M3FN)
};

} // namespace TileOps
