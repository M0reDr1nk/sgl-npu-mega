#ifndef ASCEND_OPS_RAINFUSIONFORWARD_TILING_DATA_H
#define ASCEND_OPS_RAINFUSIONFORWARD_TILING_DATA_H
 
#include <cstdint>
 
namespace Mega {
 
#define RAIN_FUSION_BASIC_BLOCK_SIZE 128
constexpr uint32_t RAIN_FUSION_PRE_LAUNCH = 2;
constexpr uint32_t RAIN_FUSION_WORKSPACE_BLOCK_SIZE_DB = 131072;
constexpr uint32_t RAIN_FUSION_WORKSPACE_BUFFER_NUM = RAIN_FUSION_PRE_LAUNCH + 1;
 
struct RainFusionForwardTilingData {
    // Tensor shape info, TND only in current migration.
    uint32_t batchSize;
    uint32_t numHeads;
    uint32_t numKvHeads;
    uint32_t headDim;
 
    uint32_t totalQToken;
    uint32_t totalKvToken;
    uint32_t maxQSeqLen;
    uint32_t maxKvSeqLen;
 
    // Sparse block shape. Keep both names for original-code and mk-code compatibility.
    uint32_t blockShapeX;
    uint32_t blockShapeY;
    uint32_t blockM;
    uint32_t blockN;
 
    // select_idx/select_num_idx metadata.
    // selectQBlockNum is select_idx.shape[0].
    // totalQBlocks matches original flattened meaning: selectQBlockNum * numHeads.
    uint32_t selectQBlockNum;
    uint32_t totalQBlocks;
    uint32_t firstQBlockNum;
    uint32_t maxKvBlockNum;
    uint32_t maxNumBlocksPerBatch;
 
    // GQA metadata.
    uint32_t gqaGroupSize;
    uint32_t qNBlockTile;
    uint32_t qNBlockNumPerGroup;
    uint32_t curQNBlockNum;
 
    // Tile shape chosen by megakernel tiling.
    uint32_t qTileSize;       // 128
    uint32_t numHeadsInTile;  // 1 for original RainFusion kernel logic
    uint32_t kvHeadsInTile;   // 1
 
    // Layout / dtype / mode.
    uint32_t queryLayout;     // 0=TND, 1=BNSD
    uint32_t kvCacheLayout;   // 0=TND, 1=BNSD
    uint32_t layout;          // optional framework-side alias
    uint32_t dtype;
    uint32_t sparseMode;
    uint32_t maskType;
    uint32_t innerPrecise;
 
    // Seq length mode. Current TND path keeps actual_seq_lengths as runtime inputs.
    uint32_t useUniformQSeqlen;
    uint32_t useUniformKvSeqlen;
 
    // Scale value stored as uint bits for device-side reinterpret.
    uint32_t scaleValueBits;
 
    // Reserved compatibility fields.
    // Kept because original RainFusion had task/workspace fields, but megakernel owns tileNum.
    uint32_t totalTaskNum;
    uint32_t firstBatchTaskNum;
    uint32_t blockDim;
    uint32_t coreNum;
    uint32_t numTiles;
    uint32_t tilePerBatch;
 
    // Optional workspace layout. Keep zero if megakernel does not use original workspace partition.
    uint64_t mm1OutSize;
    uint64_t smOnlineOutSize;
    uint64_t mm2OutSize;
    uint64_t updateSize;
    uint64_t workSpaceSize;
 
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
    uint32_t reserved3;
};
 
}  // namespace Mega
 
#endif  // ASCEND_OPS_RAINFUSIONFORWARD_TILING_DATA_H