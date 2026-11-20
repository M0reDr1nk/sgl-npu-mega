#ifndef MEGA_KV_QUANT_SPARSE_FLASH_ATTENTION_TILING_DATA_H
#define MEGA_KV_QUANT_SPARSE_FLASH_ATTENTION_TILING_DATA_H

#include <cstdint>

namespace Mega {

enum KvQuantSparseFlashAttentionDType : uint32_t {
    QSFA_DTYPE_UNKNOWN = 0,
    QSFA_DTYPE_FLOAT16 = 1,
    QSFA_DTYPE_BFLOAT16 = 2,
    QSFA_DTYPE_FLOAT8_E4M3FN = 3,
    QSFA_DTYPE_HIFLOAT8 = 4,
    QSFA_DTYPE_INT8 = 5,
};

enum KvQuantSparseFlashAttentionLayout : uint32_t {
    QSFA_LAYOUT_BSND = 0,
    QSFA_LAYOUT_TND = 1,
    QSFA_LAYOUT_PA_BSND = 2,
};

struct KvQuantSparseFlashAttentionBaseParamsMla {
    uint32_t batchSize = 0;
    uint32_t seqSize = 0;
    uint32_t qSeqSize = 0;
    int64_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t actualLenDimsQ = 0;
    uint32_t actualLenDimsKV = 0;
    float scaleValue = 1.0F;
    uint32_t nNumOfQInOneGroup = 0;
    uint32_t outputLayout = QSFA_LAYOUT_BSND;
    uint32_t sparseMode = 0;
    int64_t sparseBlockSize = 1;
    uint32_t sparseBlockCount = 0;
    int64_t dSizeVInput = 656;
    uint32_t isActualLenDimsNull = 0;
    uint32_t isActualLenDimsKVNull = 0;
};

struct KvQuantSparseFlashAttentionSplitKVParamsMla {
    uint32_t s2 = 1;
    uint32_t accumOutSize = 0;
    uint32_t logSumExpSize = 0;
};

struct KvQuantSparseFlashAttentionSingleCoreParamsMla {
    uint32_t usedCoreNum = 1;
};

struct KvQuantSparseFlashAttentionSingleCoreTensorSizeMla {
    uint32_t mmResUbSize = 0;
    uint32_t bmm2ResUbSize = 0;
};

struct KvQuantSparseFlashAttentionInnerSplitParams {
    uint32_t mBaseSize = 64;
    uint32_t s2BaseSize = 128;
};

// The first five fields intentionally preserve the original arch35 tiling ABI.
// The remaining fields describe megakernel-owned decode tiling and dispatch.
struct KvQuantSparseFlashAttentionTilingDataMla {
    KvQuantSparseFlashAttentionBaseParamsMla baseParams;
    KvQuantSparseFlashAttentionSplitKVParamsMla splitKVParams;
    KvQuantSparseFlashAttentionSingleCoreParamsMla singleCoreParams;
    KvQuantSparseFlashAttentionSingleCoreTensorSizeMla singleCoreTensorSize;
    KvQuantSparseFlashAttentionInnerSplitParams innerSplitParams;

    uint32_t queryDtype = QSFA_DTYPE_UNKNOWN;
    uint32_t keyDtype = QSFA_DTYPE_UNKNOWN;
    uint32_t outputDtype = QSFA_DTYPE_UNKNOWN;
    uint32_t queryLayout = QSFA_LAYOUT_BSND;
    uint32_t keyLayout = QSFA_LAYOUT_BSND;
    uint32_t originalHeadNum = 0;
    uint32_t headsPerTile = 0;
    uint32_t headTilesPerBatch = 1;
    uint32_t totalTileNum = 0;
    uint32_t mkBatchSize = 1;
    uint32_t mkDecodeOnly = 1;
    uint32_t originalQSeqSize = 1;
    uint32_t reserved1 = 0;
};

} // namespace Mega

using KvQuantSparseFlashAttentionTilingDataMla = Mega::KvQuantSparseFlashAttentionTilingDataMla;

#endif
