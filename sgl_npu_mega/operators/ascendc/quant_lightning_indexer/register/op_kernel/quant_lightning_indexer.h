#ifndef ASCEND_OPS_QUANT_LIGHTNING_INDEXER_MK_H
#define ASCEND_OPS_QUANT_LIGHTNING_INDEXER_MK_H

#include "kernel_operator.h"

#include "../op_host/quant_lightning_indexer_tiling_data.h"

using QLITilingData = Mega::QuantLightningIndexerTilingData;

#include "arch35/quant_lightning_indexer_kernel.h"

namespace Mega {

struct QuantLightningIndexerMkParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR weights;
    GM_ADDR queryScale;
    GM_ADDR keyScale;
    GM_ADDR actualSeqLengthsQ;
    GM_ADDR actualSeqLengthsK;
    GM_ADDR blockTable;
    GM_ADDR workspace;
    GM_ADDR sparseIndices;
};

template <typename QliType>
class QuantLightningIndexerMkKernel : public QLIKernel::QuantLightningIndexerKernel<QliType> {
public:
    using Base = QLIKernel::QuantLightningIndexerKernel<QliType>;
    using SCORE_T = typename Base::SCORE_T;
    using Q_T = typename Base::Q_T;
    using K_T = typename Base::K_T;
    using W_T = typename Base::W_T;
    using SCALE_T = typename Base::SCALE_T;

    __aicore__ inline QuantLightningIndexerMkKernel() {}

    __aicore__ inline void Process(
        const QuantLightningIndexerMkParams &params,
        __gm__ QLITilingData *tiling,
        uint32_t tileId,
        uint32_t tileNum)
    {
        if (!IsValidTile(tiling, tileId, tileNum)) {
            return;
        }

        AscendC::TPipe pipe;
        InitConstInfo(tiling);
        InitActualSeqLen(params, tiling);
        InitTileRange(tiling, tileId);
        // Tiles past a runtime-short query sequence have no work.  Return
        // before allocating cross-core events; otherwise the unconditional
        // event drain below would wait for credits that were never produced.
        if (!this->splitCoreInfo.isCoreEnable) {
            return;
        }
        InitKernel(params, &pipe);
        Base::Process();
        DrainSecondaryVectorFlags();
    }

private:
    __aicore__ inline void DrainSecondaryVectorFlags()
    {
        if ASCEND_IS_AIC {
            // The original one-shot kernel leaves AIV1's two ping-pong credits pending.
            // MK workers must drain them before the same AIC starts another tile.
            AscendC::CrossCoreWaitFlag<QLICommon::ConstInfo::QLI_SYNC_MODE4, PIPE_FIX>(
                QLICommon::ConstInfo::CROSS_VC_EVENT + QLICommon::ConstInfo::AIV0_AIV1_OFFSET);
            AscendC::CrossCoreWaitFlag<QLICommon::ConstInfo::QLI_SYNC_MODE4, PIPE_FIX>(
                QLICommon::ConstInfo::CROSS_VC_EVENT + QLICommon::ConstInfo::AIV0_AIV1_OFFSET + 1);
        }
    }

    __aicore__ inline bool IsValidTile(
        __gm__ QLITilingData *tiling,
        uint32_t tileId,
        uint32_t tileNum)
    {
        if (tileNum == 0 || tileId >= tileNum || tileId >= tiling->totalTileNum) {
            return false;
        }
        if (tiling->mkTileMode != QLI_MK_TILE_B_GS1 ||
            tiling->s1Size == 0 || tiling->s1BaseSize == 0 || tiling->n2Size != 1) {
            return false;
        }
        return tileId < tiling->totalTileNum;
    }

    __aicore__ inline void InitConstInfo(__gm__ QLITilingData *tiling)
    {
        this->usedCoreNum = 1;
        this->constInfo.batchSize = tiling->bSize;
        this->constInfo.tSize = tiling->tSize;
        this->constInfo.qHeadNum = tiling->gSize;
        this->constInfo.gSize = tiling->gSize;
        this->constInfo.kHeadNum = 1;
        this->constInfo.headDim = Base::HEAD_DIM;
        this->constInfo.qSeqSize = tiling->s1Size;
        this->constInfo.kSeqSize = tiling->s2Size;
        this->constInfo.sparseCount = tiling->sparseCount;
        this->constInfo.keyStride0 = tiling->keyStride0;
        this->constInfo.keyDequantScaleStride0 = tiling->keyDequantScaleStride0;
        this->constInfo.kCacheBlockSize = tiling->blockSize;
        this->constInfo.maxBlockNumPerBatch = tiling->maxBlockNumPerBatch;
        this->constInfo.attenMaskFlag = (tiling->sparseMode == 3);
        this->constInfo.outputLayout = QLICommon::LI_LAYOUT::BSND;
        this->constInfo.isAccumSeqS1 = false;
        this->constInfo.isAccumSeqS2 = false;
        this->constInfo.isLDOpen = false;
        this->constInfo.s1BaseSize = tiling->s1BaseSize;
        this->constInfo.s2BaseSize = tiling->s2BaseSize;
        this->constInfo.mBaseSize = tiling->mBaseSize;
        this->constInfo.setL2DisableFlag = true;
    }

    __aicore__ inline void InitActualSeqLen(
        const QuantLightningIndexerMkParams &params,
        __gm__ QLITilingData *tiling)
    {
        // Sequence lengths are runtime data.  Prefer the input tensors so a
        // captured graph can be replayed with different request lengths.
        // The copies embedded in tiling data remain as a compatibility
        // fallback for legacy callers that pass null length tensors.
        if (params.actualSeqLengthsQ != nullptr) {
            this->constInfo.actualLenQDims = this->constInfo.batchSize;
            this->actualSeqLengthsGmQ.SetGlobalBuffer(
                (__gm__ uint32_t *)params.actualSeqLengthsQ,
                this->constInfo.actualLenQDims);
        } else {
            this->constInfo.actualLenQDims = tiling->actualSeqQNum;
            if (this->constInfo.actualLenQDims > 0) {
                this->actualSeqLengthsGmQ.SetGlobalBuffer(
                    (__gm__ uint32_t *)tiling->actualSeqQ,
                    this->constInfo.actualLenQDims);
            }
        }

        if (params.actualSeqLengthsK != nullptr) {
            this->constInfo.actualLenDims = this->constInfo.batchSize;
            this->actualSeqLengthsGm.SetGlobalBuffer(
                (__gm__ uint32_t *)params.actualSeqLengthsK,
                this->constInfo.actualLenDims);
        } else {
            this->constInfo.actualLenDims = tiling->actualSeqKNum;
            if (this->constInfo.actualLenDims > 0) {
                this->actualSeqLengthsGm.SetGlobalBuffer(
                    (__gm__ uint32_t *)tiling->actualSeqK,
                    this->constInfo.actualLenDims);
            }
        }
    }

    __aicore__ inline void InitTileRange(__gm__ QLITilingData *tiling, uint32_t tileId)
    {
        uint32_t s1TileNum = QLICommon::CeilDiv(tiling->s1Size, tiling->s1BaseSize);
        uint32_t tilesPerBatch = s1TileNum * tiling->n2Size;
        uint32_t bIdx = tileId / tilesPerBatch;
        uint32_t localTileId = tileId % tilesPerBatch;
        uint32_t gS1Idx = localTileId / tiling->n2Size;
        uint32_t n2Idx = localTileId % tiling->n2Size;
        uint32_t bN2Idx = bIdx * tiling->n2Size + n2Idx;
        uint32_t actualSeqQ = this->GetActualSeqLen(
            bIdx,
            this->constInfo.actualLenQDims,
            this->constInfo.isAccumSeqS1,
            this->actualSeqLengthsGmQ,
            this->constInfo.qSeqSize);
        uint32_t actualSeqK = this->GetActualSeqLen(
            bIdx,
            this->constInfo.actualLenDims,
            this->constInfo.isAccumSeqS2,
            this->actualSeqLengthsGm,
            this->constInfo.kSeqSize);

        this->splitCoreInfo.isCoreEnable =
            gS1Idx * this->constInfo.s1BaseSize < actualSeqQ ||
            (actualSeqQ == 0 && gS1Idx == 0);
        this->splitCoreInfo.isLD = false;
        this->splitCoreInfo.bN2Start = bN2Idx;
        this->splitCoreInfo.bN2End = bN2Idx;
        this->splitCoreInfo.gS1Start = gS1Idx;
        this->splitCoreInfo.gS1End = gS1Idx;
        this->splitCoreInfo.s2Start = 0;

        uint32_t validS2Len = actualSeqK;
        if (this->constInfo.attenMaskFlag && actualSeqK > 0) {
            int32_t validS2LenBase = static_cast<int32_t>(actualSeqK) -
                                     static_cast<int32_t>(actualSeqQ);
            int32_t blockEnd = static_cast<int32_t>(
                (gS1Idx + 1) * this->constInfo.s1BaseSize);
            int32_t causalValidS2Len = validS2LenBase + blockEnd;
            causalValidS2Len = QLICommon::Min(causalValidS2Len,
                                              static_cast<int32_t>(actualSeqK));
            causalValidS2Len = QLICommon::Max(causalValidS2Len, 1);
            validS2Len = static_cast<uint32_t>(causalValidS2Len);
        }
        this->splitCoreInfo.s2End = validS2Len == 0
            ? 0
            : QLICommon::CeilDiv(validS2Len, this->constInfo.s2BaseSize) - 1;
    }

    __aicore__ inline void InitKernel(
        const QuantLightningIndexerMkParams &params,
        AscendC::TPipe *pipe)
    {
        if ASCEND_IS_AIV {
            this->tmpBlockIdx = GetBlockIdx();
            this->aiCoreIdx = this->tmpBlockIdx / 2;
        } else {
            this->tmpBlockIdx = GetBlockIdx();
            this->aiCoreIdx = this->tmpBlockIdx;
        }
        this->pipe = pipe;

        uint64_t singleCoreScoreSize =
            this->constInfo.s1BaseSize *
            QLICommon::Align((uint64_t)this->constInfo.kSeqSize,
                             (uint64_t)this->constInfo.s2BaseSize) *
            sizeof(SCORE_T);
        AscendC::GlobalTensor<SCORE_T> scoreGm;
        scoreGm.SetGlobalBuffer((__gm__ SCORE_T *)(
            params.workspace + this->aiCoreIdx * singleCoreScoreSize));

        if ASCEND_IS_AIV {
            this->vectorService.InitParams(this->constInfo, (const QLITilingData *)nullptr);
            this->indiceOutGm.SetGlobalBuffer((__gm__ int32_t *)params.sparseIndices);
            this->weightsGm.SetGlobalBuffer((__gm__ W_T *)params.weights);
            this->qScaleGm.SetGlobalBuffer((__gm__ SCALE_T *)params.queryScale);
            this->kScaleGm.SetGlobalBuffer((__gm__ SCALE_T *)params.keyScale);
            if (this->constInfo.setL2DisableFlag) {
                this->kScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            this->blockTableGm.SetGlobalBuffer((__gm__ int32_t *)params.blockTable);
            this->vectorService.InitVecInputTensor(
                this->weightsGm,
                this->qScaleGm,
                this->kScaleGm,
                this->indiceOutGm,
                this->blockTableGm);
            this->vectorService.InitVecWorkspaceTensor(scoreGm);
        } else {
            this->matmulService.InitParams(this->constInfo);
            this->queryGm.SetGlobalBuffer((__gm__ Q_T *)params.query);
            this->keyGm.SetGlobalBuffer((__gm__ K_T *)params.key);
            if (this->constInfo.setL2DisableFlag) {
                this->keyGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            if constexpr (QliType::pageAttention) {
                this->blockTableGm.SetGlobalBuffer(
                    (__gm__ int32_t *)params.blockTable);
            }
            this->matmulService.InitMm1GlobalTensor(
                this->blockTableGm,
                this->keyGm,
                this->queryGm);
        }
        this->InitBuffers();
    }
};

} // namespace Mega

#endif // ASCEND_OPS_QUANT_LIGHTNING_INDEXER_MK_H
