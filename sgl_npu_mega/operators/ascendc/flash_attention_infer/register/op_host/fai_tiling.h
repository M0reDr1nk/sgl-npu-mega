//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_FAI_TILING_H
#define MEGAKERNEL_FAI_TILING_H
#define NUM0 0
#define NUM1 1
#define NUM2 2
#define NUM3 3
#define NUM4 4
#define NUM5 5
#define NUM6 6
#define NUM7 7
#define NUM8 8
#define NUM9 9
#define NUM10 10
#define NUM11 11
#define NUM12 12
#define NUM13 13
#define NUM14 14
#define NUM15 15
#define NUM16 16
#define NUM17 17
#define NUM18 18
#define NUM19 19
#define NUM20 20
#define NUM21 21
#define NUM32 32
#define NUM64 64
#define NUM128 128
#define NUM256 256
#define NUM512 512
#define WORKSPACE_BLOCK_SIZE_DB 131072

#include "common_type.hpp"

namespace FAInferTiling{

//     enum class MaskType { NO_MASK = 0, MASK_SPEC = 1 };

//     struct FAInfo {
//         int32_t numSeqlenTilesTotal = 0;
//         int32_t numTokens = 0;
//         int32_t numHeads = 0;
//         int32_t numHeadsTotal = 0;
//         int32_t embeddingSize = 0;
//         int32_t numBlocks = 0;
//         int32_t blockSize = 0;
//         int32_t kvHeads = 0;
//         int32_t kvHeadsTotal = 0;
//         int32_t batch = 0;
// //        int64_t* qSeqlenList{nullptr};
// //        int64_t* kvSeqlenList{nullptr};
//         int64_t* qSeqlen{nullptr};
//         MaskType maskType = MaskType::MASK_SPEC;
//     };

//     struct FATilingData {
//         uint32_t numHeads = 0;
//         uint32_t embeddingSize = 0;
//         uint32_t numBlocks = 0;
//         uint32_t blockSize = 0;
//         uint32_t maxKvSeqlen = 0;
//         uint32_t kvHeads = 0;
//         uint32_t batch = 0;
//         uint32_t maxNumBlocksPerBatch = 0;
// //        uint32_t firstBatchTaskNum = 0;
// //        uint32_t totalTaskNum = 0;
//         uint32_t maskType = 0;
//         uint64_t mm1OutSize = 0;
//         uint64_t smOnlineOutSize = 0;
//         uint64_t mm2OutSize = 0;
//         uint64_t UpdateSize = 0;
//         uint64_t workSpaceSize = 0;
//         float scaleValue = 0.0;
//         uint32_t numHeadsTotal = 0;
//         uint32_t kvHeadsTotal = 0;
//         uint32_t numSeqlenTilesTotal = 0;
//     };

    void FillBasicTilingData(const FAInfo &faInfo, FATilingData &faTilingData, int64_t maxSeqlen);

    uint32_t GetQNBlockTile(int64_t qSeqlen, uint32_t groupSize);

    uint32_t GetQSBlockTile(int64_t kvSeqlen);


    void FillSplitCoreTilingData(const FAInfo &faInfo, FATilingData &faTilingData);

    void FillWorkSpaceTilingData(uint32_t blockDim, FATilingData &faTilingData);


    int32_t GetFATilingParam(const FAInfo &faInfo, uint32_t blockDim, FATilingData &faTilingData, int64_t maxSeqlens);
}
#endif //MEGAKERNEL_FAI_TILING_H
