#include "moe_gating_top_k_softmax_tiling_def.h"

static const int32_t DIM_0 = 0;
static const int32_t DIM_1 = 1;
static const int32_t DIM_2 = 2;
static const int32_t SIZE_2 = 2;
static const int32_t SIZE_3 = 3;
static const int32_t TWO = 2;
static const int32_t SIX = 6;
static const int32_t FP32_SIZE = 4;
static const int32_t FP16_SIZE = 2;
static const int32_t BF16_SIZE = 2;
static const int32_t INT32_SIZE = 4;
static const int32_t BOOL_SIZE = 1;
static const int64_t BLOCK_SIZE = 32;
static const int64_t ALIGN_NUM = 32;
static const int64_t BUFFER_SIZE = 96;
static const int64_t BLOCK_B32_SIZE = 8;
static const int64_t REPEAT_B32_SIZE = 64;
static const int64_t MAX_COL = 1024;
static const bool IS_SOFTMAX_REUSE_SOURCE = true;
static const bool IS_TOP_K_REUSE_SOURCE = true;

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
    // 对齐成32个数处理
    return CeilDiv(col, ALIGN_NUM) * ALIGN_NUM;
}

static uint32_t GenIndicesMask(int64_t k) {
    uint32_t mask = TWO;  // 10
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | TWO;
    }
    return mask;
}

static uint32_t GenValuesMask(int64_t k) {
    uint32_t mask = 1;  // 01
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | 1;
    }
    return mask;
}
bool isBufferSizeEnough(const uint32_t curRowInUb, const uint32_t gatingAlignCol_,
                                                        const int64_t tmpUbSize, const uint32_t k_) {
    // 输出row_idx使用的内存
    int64_t rowIdxOutBufferSize = calcUbAlignBufferSize(curRowInUb, k_, INT32_SIZE);

    // 输入finished使用的内存，因为启用了double buffer，因此共计使用两块
    int64_t finishedBufferSize = CeilDiv(BOOL_SIZE * curRowInUb, BLOCK_SIZE) * BLOCK_SIZE;

    // 通用内存，大小为r*E，元素大小取可能的最大值，即32位
    // 共计使用六块：Double Buffer输入x使用两块，输出y及expert_idx使用两块，通用缓存使用两块
    int64_t generalBufferSize = curRowInUb * gatingAlignCol_ * INT32_SIZE;

    // 判断内存是否越界
    if (rowIdxOutBufferSize + BUFFER_SIZE + finishedBufferSize * TWO + generalBufferSize * SIX > tmpUbSize) {
        return false;
    }
    return true;
}

uint32_t calcMaxRowInUb(const int64_t ubSize_, const uint32_t k_,  const uint32_t blockRow, const uint32_t gatingAlignCol) {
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
MoeGatingTopKSoftmaxPerfTilingData DoOpTiling(uint32_t row, uint32_t col, uint32_t k, uint32_t ubSize, uint32_t coreNum) {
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
    tilingData.colBytesAlign = CeilDiv(col, BLOCK_SIZE / FP32_SIZE) * (BLOCK_SIZE / FP32_SIZE);
    tilingData.colAlign = gatingAlignCol;
    tilingData.ubLoopOfFormerBlock = CeilDiv(tilingData.blockFormer, maxRow);
    tilingData.ubFormer = maxRow;
    tilingData.ubTailOfFormerBlock = tilingData.blockFormer -
                                        (tilingData.ubLoopOfFormerBlock - 1) * tilingData.ubFormer;
    tilingData.ubLoopOfTailBlock = CeilDiv(tilingData.blockTail, maxRow);
    tilingData.ubTailOfTailBlock = tilingData.blockTail -
                                    (tilingData.ubLoopOfTailBlock - 1) * tilingData.ubFormer;
    tilingData.topKValuesMask = GenValuesMask(k);
    tilingData.topKIndicesMask = GenIndicesMask(k);
    tilingData.bufferElemSize = maxRow * gatingAlignCol;
    return tilingData;
}

// set_([^\(]+)\(+ --> = 
