#ifndef MOE_GATING_TOPK_SOFTMAX_TILING_PERF_H
#define MOE_GATING_TOPK_SOFTMAX_TILING_PERF_H
#include "moe_gating_top_k_softmax_tiling_def.h"
#include <cstdint>

namespace MoeGatingTopKSoftmaxTilng {

static const int32_t TWO = 2;
static const int32_t SIX = 6;
static const int64_t BLOCK_SIZE = 32;
static const int64_t ALIGN_NUM = 32;
static const int64_t BUFFER_SIZE = 96;
static const int64_t BLOCK_B32_SIZE = 8;
static const int64_t INT32_SIZE = 4;
static const int64_t BOOL_SIZE = 1;

static inline uint32_t CeilDiv(uint32_t value, uint32_t factor) {
    if (factor == 0) {
        return value;
    }
    return (value + factor - 1) / factor;
}

static inline int64_t calcUbAlignBufferSize(const uint32_t curRowInUb, const uint32_t col, const int typeSize) {
    return CeilDiv(col * typeSize, BLOCK_SIZE) * BLOCK_SIZE * curRowInUb;
}

static inline uint32_t calcGatingAlignCol(const uint32_t col) {
    return CeilDiv(col, ALIGN_NUM) * ALIGN_NUM;
}

static inline uint32_t GenIndicesMask(int64_t k) {
    uint32_t mask = TWO;
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | TWO;
    }
    return mask;
}

static inline uint32_t GenValuesMask(int64_t k) {
    uint32_t mask = 1;
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | 1;
    }
    return mask;
}

static inline bool isBufferSizeEnough(const uint32_t curRowInUb, const uint32_t gatingAlignCol_,
                                       const int64_t tmpUbSize, const uint32_t k_) {
    int64_t rowIdxOutBufferSize = calcUbAlignBufferSize(curRowInUb, k_, INT32_SIZE);
    int64_t finishedBufferSize = CeilDiv(BOOL_SIZE * curRowInUb, BLOCK_SIZE) * BLOCK_SIZE;
    int64_t generalBufferSize = curRowInUb * gatingAlignCol_ * INT32_SIZE;

    if (rowIdxOutBufferSize + BUFFER_SIZE + finishedBufferSize * TWO + generalBufferSize * SIX > tmpUbSize) {
        return false;
    }
    return true;
}

static inline uint32_t calcMaxRowInUb(const int64_t ubSize_, const uint32_t k_, const uint32_t blockRow, const uint32_t gatingAlignCol) {
    uint32_t ubOuter = 1;
    int64_t tmpUbSize = ubSize_;
    uint32_t curRowInUb;
    while (true) {
        curRowInUb = CeilDiv(blockRow, ubOuter);
        if (isBufferSizeEnough(curRowInUb, gatingAlignCol, tmpUbSize, k_)) {
            break;
        }
        ubOuter++;
        if (ubOuter > blockRow) {
            return 0;
        }
    }
    return curRowInUb;
}

}  // namespace MoeGatingTopKSoftmaxTilng

inline MoeGatingTopKSoftmaxPerfTilingData DoOpTiling(uint32_t row, uint32_t col, uint32_t k, uint32_t ubSize, uint32_t coreNum) {
    using namespace MoeGatingTopKSoftmaxTilng;
    MoeGatingTopKSoftmaxPerfTilingData tilingData;
    int32_t gatingAlignCol = calcGatingAlignCol(col);
    int32_t maxRow = calcMaxRowInUb(ubSize, k, CeilDiv(row, coreNum), gatingAlignCol);

    tilingData.row = row;
    tilingData.col = col;
    tilingData.k = k;
    tilingData.kAlign = CeilDiv(k, BLOCK_B32_SIZE) * BLOCK_B32_SIZE;
    tilingData.blockFormer = CeilDiv(row, coreNum);
    tilingData.blockNum = CeilDiv(row, tilingData.blockFormer);
    tilingData.blockTail = row - (tilingData.blockNum - 1) * tilingData.blockFormer;
    tilingData.colBytesAlign = CeilDiv(col, BLOCK_SIZE / 4) * (BLOCK_SIZE / 4);
    tilingData.colAlign = gatingAlignCol;
    tilingData.ubLoopOfFormerBlock = CeilDiv(tilingData.blockFormer, maxRow);
    tilingData.ubFormer = maxRow;
    tilingData.ubTailOfFormerBlock = tilingData.blockFormer - (tilingData.ubLoopOfFormerBlock - 1) * tilingData.ubFormer;
    tilingData.ubLoopOfTailBlock = CeilDiv(tilingData.blockTail, maxRow);
    tilingData.ubTailOfTailBlock = tilingData.blockTail - (tilingData.ubLoopOfTailBlock - 1) * tilingData.ubFormer;
    tilingData.topKValuesMask = GenValuesMask(k);
    tilingData.topKIndicesMask = GenIndicesMask(k);
    tilingData.bufferElemSize = maxRow * gatingAlignCol;
    tilingData.tilingKey = 0;
    return tilingData;
}

#endif