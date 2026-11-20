#pragma once

#include <cstdint>
 
enum class MaskType { NO_MASK = 0, MASK_SPEC = 1 };
 
struct fai_args{
    void *q, *k, *v, *o;
    void *mask, *blockTables;
    void *qSeq, *kvSeq, *s, *p, *oTemp;
    void *oUpdate, *tiling;
    uint64_t numHeadsInTile, kvHeadsInTile, embeddingSize;
    uint64_t batch, numHeadsTotal;
    uint64_t q_seq_len;
};
 
struct FAInfo {
    int32_t numTokens = 0;
    int32_t numHeads = 0;
    int32_t numHeadsTotal = 0;
    int32_t embeddingSize = 0;
    int32_t numBlocks = 0;
    int32_t blockSize = 0;
    int32_t kvHeads = 0;
    int32_t kvHeadsTotal = 0;
    int32_t batch = 0;
    MaskType maskType = MaskType::MASK_SPEC;
};
 
struct FATilingData{
    uint32_t numHeads = 0;
    uint32_t embeddingSize = 0;
    uint32_t numBlocks = 0;
    uint32_t blockSize = 0;
    uint32_t kvHeads = 0;
    uint32_t batch = 0;
    uint32_t maxNumBlocksPerBatch = 0;
    uint32_t maskType = 0;
    uint64_t mm1OutSize = 0;
    uint64_t smOnlineOutSize = 0;
    uint64_t mm2OutSize = 0;
    uint64_t UpdateSize = 0;
    uint64_t workSpaceSize = 0;
    float scaleValue = 0.0;
    uint32_t numHeadsTotal = 0;
    uint32_t kvHeadsTotal = 0;
    uint32_t maxKvSeqlen = 0;
};
