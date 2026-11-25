#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../op_host/rain_fusion_attention_tiling.h"
#include "rain_fusion_attention.h"
#include "kernel_common.hpp"
 
using namespace AscendC;
using namespace Mega;
using namespace NpuArch;
 
namespace {
 
constexpr uint32_t IOS_Q = 0;
constexpr uint32_t IOS_K = 1;
constexpr uint32_t IOS_V = 2;
constexpr uint32_t IOS_SELECT_IDX = 3;
constexpr uint32_t IOS_SELECT_NUM_IDX = 4;
constexpr uint32_t IOS_BLOCK_SHAPE = 5;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS = 6;
constexpr uint32_t IOS_ACTUAL_SEQ_LENGTHS_KV = 7;
constexpr uint32_t IOS_WORKSPACE_S = 8;
constexpr uint32_t IOS_WORKSPACE_P = 9;
constexpr uint32_t IOS_WORKSPACE_O_TMP = 10;
constexpr uint32_t IOS_WORKSPACE_O_UPDATE = 11;
constexpr uint32_t IOS_BLOCK_TABLE = 12;
constexpr uint32_t IOS_DEBUG_BUF = 13;
constexpr uint32_t IOS_Y = 14;
 
__aicore__ inline RainFusionMkParams ParseIos(__gm__ uint8_t *ios)
{
    __gm__ uint64_t *iosPtr = (__gm__ uint64_t *)((__gm__ char *)ios);
 
    RainFusionMkParams params;
    params.q = (GM_ADDR)iosPtr[IOS_Q];
    params.k = (GM_ADDR)iosPtr[IOS_K];
    params.v = (GM_ADDR)iosPtr[IOS_V];
    params.selectIdx = (GM_ADDR)iosPtr[IOS_SELECT_IDX];
    params.selectNumIdx = (GM_ADDR)iosPtr[IOS_SELECT_NUM_IDX];
    params.blockShape = (GM_ADDR)iosPtr[IOS_BLOCK_SHAPE];
    params.actualQSeqLen = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS];
    params.actualKvSeqLen = (GM_ADDR)iosPtr[IOS_ACTUAL_SEQ_LENGTHS_KV];
    
    params.workspaceS = (GM_ADDR)iosPtr[IOS_WORKSPACE_S];
    params.workspaceP = (GM_ADDR)iosPtr[IOS_WORKSPACE_P];
    params.workspaceOTmp = (GM_ADDR)iosPtr[IOS_WORKSPACE_O_TMP];
    params.workspaceOUpdate = (GM_ADDR)iosPtr[IOS_WORKSPACE_O_UPDATE]; 
    params.mask = nullptr;
    params.blockTable = (GM_ADDR)iosPtr[IOS_BLOCK_TABLE];
    
    params.debugBuf = (GM_ADDR)iosPtr[IOS_DEBUG_BUF];

    params.y = (GM_ADDR)iosPtr[IOS_Y];
    return params;
}
 
__aicore__ inline RainFusionForwardTilingData LoadTiling(__gm__ uint8_t *args)
{
    RainFusionForwardTilingData tiling;
    __gm__ RainFusionForwardTilingData *src = (__gm__ RainFusionForwardTilingData *)args;
 
    tiling.batchSize = src->batchSize;
    tiling.numHeads = src->numHeads;
    tiling.numKvHeads = src->numKvHeads;
    tiling.headDim = src->headDim;
    tiling.totalQToken = src->totalQToken;
    tiling.totalKvToken = src->totalKvToken;
    tiling.maxQSeqLen = src->maxQSeqLen;
    tiling.maxKvSeqLen = src->maxKvSeqLen;
 
    tiling.blockShapeX = src->blockShapeX;
    tiling.blockShapeY = src->blockShapeY;
    tiling.blockM = src->blockM;
    tiling.blockN = src->blockN;
 
    tiling.selectQBlockNum = src->selectQBlockNum;
    tiling.totalQBlocks = src->totalQBlocks;
    tiling.firstQBlockNum = src->firstQBlockNum;
    tiling.maxKvBlockNum = src->maxKvBlockNum;
    tiling.maxNumBlocksPerBatch = src->maxNumBlocksPerBatch;
 
    tiling.gqaGroupSize = src->gqaGroupSize;
    tiling.qNBlockTile = src->qNBlockTile;
    tiling.qNBlockNumPerGroup = src->qNBlockNumPerGroup;
    tiling.curQNBlockNum = src->curQNBlockNum;
 
    tiling.qTileSize = src->qTileSize;
    tiling.numHeadsInTile = src->numHeadsInTile;
    tiling.kvHeadsInTile = src->kvHeadsInTile;
 
    tiling.queryLayout = src->queryLayout;
    tiling.kvCacheLayout = src->kvCacheLayout;
    tiling.layout = src->layout;
    tiling.dtype = src->dtype;
    tiling.sparseMode = src->sparseMode;
    tiling.maskType = src->maskType;
    tiling.innerPrecise = src->innerPrecise;
 
    tiling.useUniformQSeqlen = src->useUniformQSeqlen;
    tiling.useUniformKvSeqlen = src->useUniformKvSeqlen;
    tiling.scaleValueBits = src->scaleValueBits;
 
    tiling.totalTaskNum = src->totalTaskNum;
    tiling.firstBatchTaskNum = src->firstBatchTaskNum;
    tiling.blockDim = src->blockDim;
    tiling.coreNum = src->coreNum;
    tiling.numTiles = src->numTiles;
    tiling.tilePerBatch = src->tilePerBatch;
 
    tiling.mm1OutSize = src->mm1OutSize;
    tiling.smOnlineOutSize = src->smOnlineOutSize;
    tiling.mm2OutSize = src->mm2OutSize;
    tiling.updateSize = src->updateSize;
    tiling.workSpaceSize = src->workSpaceSize;
 
    tiling.reserved0 = src->reserved0;
    tiling.reserved1 = src->reserved1;
    tiling.reserved2 = src->reserved2;
    tiling.reserved3 = src->reserved3;
 
    return tiling;
}
 
template <typename InputDtype, typename SoftmaxDtype>
__aicore__ inline void RunRainFusionTnd(
    const RainFusionMkParams &params,
    const RainFusionForwardTilingData &tiling,
    uint32_t tileId,
    uint32_t tileNum)
{
    using ArchTag = Arch::AtlasA2;
 
    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutV = layout::RowMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutLse = layout::RowMajor;
    using LayoutMask = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutUpdate = layout::RowMajor;
 
    using L1TileShapeQK = GemmShape<Q_TILE_CEIL, 128, 128>;
    using L0TileShapeQK = GemmShape<128, 128, 128>;
    using DispatchPolicyQK = Gemm::MmadAtlasA2SFAIQK<false, false>;
    using QType = Gemm::GemmType<InputDtype, LayoutQ>;
    using KType = Gemm::GemmType<InputDtype, LayoutK>;
    using SType = Gemm::GemmType<SoftmaxDtype, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK,
                                               QType, KType, SType>;
 
    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = GemmShape<128, 128, 128>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2SFAIPV<false, false>;
    using PType = Gemm::GemmType<InputDtype, LayoutP>;
    using VType = Gemm::GemmType<InputDtype, LayoutV>;
    using OTmpType = Gemm::GemmType<SoftmaxDtype, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV,
                                               PType, VType, OTmpType>;
 
    using DispatchPolicyOnlineSoftmax =
        Epilogue::EpilogueAtlasA2OnlineSoftmax<Epilogue::LseMode::NONE, SoftmaxDtype>;
    using MaskType = Gemm::GemmType<int8_t, LayoutMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType>;
 
    using DispatchPolicyRescaleO =
        Epilogue::EpilogueAtlasA2RescaleO<Epilogue::LseMode::NONE, SoftmaxDtype>;
    using OType = Gemm::GemmType<InputDtype, LayoutO>;
    using OUpdateType = Gemm::GemmType<SoftmaxDtype, LayoutUpdate>;
    using LseType = Gemm::GemmType<float, LayoutLse>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType, LseType>;
 
    using KernelType =
        RainFusionAttentionMkKernel<BlockMmadQK, BlockMmadPV,
                                    EpilogueOnlineSoftmax, EpilogueRescaleO,
                                    false, 0, 0>; //0 = TND 
 
    KernelType op;
    op.ProcessOneTile(params, tiling, tileId, tileNum);
}
 
} // namespace
 
extern "C" __attribute__((noinline)) __aicore__ void rain_fusion_attention_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    RainFusionMkParams params = ParseIos(ios);
    RainFusionForwardTilingData tiling = LoadTiling(args);
 
    uint32_t tileId = static_cast<uint32_t>(tId);
    uint32_t tileNum = static_cast<uint32_t>(tCnt);
 
    //  0=FP16, 2=BF16；innerPrecise 0=float softmax, 1=half softmax。
    if (tiling.dtype == 2) {
        RunRainFusionTnd<bfloat16_t, float>(params, tiling, tileId, tileNum);
    } else {
        if (tiling.innerPrecise == 0) {
            RunRainFusionTnd<half, float>(params, tiling, tileId, tileNum);
        } else {
            RunRainFusionTnd<half, half>(params, tiling, tileId, tileNum);
        }
    }
}
 
extern "C" __global__ __aicore__ void rain_fusion_attention()
{
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    rain_fusion_attention_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}