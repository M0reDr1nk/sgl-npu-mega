#ifndef MEGA_KV_QUANT_SPARSE_FLASH_ATTENTION_KERNEL_H
#define MEGA_KV_QUANT_SPARSE_FLASH_ATTENTION_KERNEL_H

#include "kernel_operator.h"

#include "../op_host/kv_quant_sparse_flash_attention_tiling_data.h"
#include "arch35/kv_quant_sparse_flash_attention_kernel_mla.h"

namespace Mega {

struct KvQuantSparseFlashAttentionMkParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR sparseIndices;
    GM_ADDR blockTable;
    GM_ADDR actualSeqLengthsQ;
    GM_ADDR actualSeqLengthsKv;
    GM_ADDR workspace;
    GM_ADDR attentionOut;
};

struct KvQuantSparseFlashAttentionTileParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR sparseIndices;
    GM_ADDR blockTable;
    GM_ADDR actualSeqLengthsQ;
    GM_ADDR actualSeqLengthsKv;
    GM_ADDR workspace;
    GM_ADDR attentionOut;
    uint32_t s1Idx;
};

__aicore__ inline GM_ADDR AddByteOffset(GM_ADDR addr, uint64_t offset)
{
    return (GM_ADDR)((__gm__ uint8_t *)addr + offset);
}

__aicore__ inline void CopyTilingDataFromGm(
    const __gm__ KvQuantSparseFlashAttentionTilingDataMla *src,
    KvQuantSparseFlashAttentionTilingDataMla &dst)
{
    static_assert(sizeof(KvQuantSparseFlashAttentionTilingDataMla) % sizeof(uint32_t) == 0,
        "QSFA tiling data must be uint32_t aligned for the GM-to-local copy.");
    const __gm__ uint32_t *srcWords =
        (const __gm__ uint32_t *)src;
    uint32_t *dstWords = (uint32_t *)&dst;
#pragma unroll
    for (uint32_t i = 0;
         i < sizeof(KvQuantSparseFlashAttentionTilingDataMla) / sizeof(uint32_t);
         ++i) {
        dstWords[i] = srcWords[i];
    }
}

__aicore__ inline bool BuildDecodeTileParams(
    const KvQuantSparseFlashAttentionMkParams &params,
    __gm__ KvQuantSparseFlashAttentionTilingDataMla *tiling,
    uint32_t tileId,
    uint32_t tileNum,
    KvQuantSparseFlashAttentionTileParams &tile)
{
    if (tileNum == 0 || tileId >= tileNum || tileId >= tiling->totalTileNum ||
        tiling->mkDecodeOnly == 0 || tiling->baseParams.qSeqSize != 1 ||
        tiling->headTilesPerBatch == 0 || tiling->headsPerTile == 0 ||
        tiling->originalQSeqSize == 0 || tiling->mkBatchSize == 0) {
        return false;
    }

    const uint32_t queryTileIdx = tileId / tiling->headTilesPerBatch;
    const uint32_t batchIdx = queryTileIdx / tiling->originalQSeqSize;
    const uint32_t s1Idx = queryTileIdx % tiling->originalQSeqSize;
    const uint32_t headTileIdx = tileId % tiling->headTilesPerBatch;
    const uint32_t headStart = headTileIdx * tiling->headsPerTile;
    if (batchIdx >= tiling->mkBatchSize ||
        headStart + tiling->headsPerTile > tiling->originalHeadNum) {
        return false;
    }

    constexpr uint64_t queryElementBytes = 2;
    constexpr uint64_t outputElementBytes = 2;
    constexpr uint64_t queryHeadDim = 576;
    constexpr uint64_t outputHeadDim = 512;
    constexpr uint64_t packedKeyBytes = 656;

    const uint64_t queryHeadOffset =
        ((static_cast<uint64_t>(batchIdx) * tiling->originalQSeqSize + s1Idx) *
         tiling->originalHeadNum + headStart) *
        queryHeadDim * queryElementBytes;
    const uint64_t outputHeadOffset =
        ((static_cast<uint64_t>(batchIdx) * tiling->originalQSeqSize + s1Idx) *
         tiling->originalHeadNum + headStart) *
        outputHeadDim * outputElementBytes;
    const uint64_t sparseOffset =
        (static_cast<uint64_t>(batchIdx) * tiling->originalQSeqSize + s1Idx) *
        tiling->baseParams.sparseBlockCount * sizeof(int32_t);

    tile.query = AddByteOffset(params.query, queryHeadOffset);
    tile.attentionOut = AddByteOffset(params.attentionOut, outputHeadOffset);
    tile.sparseIndices = AddByteOffset(params.sparseIndices, sparseOffset);
    tile.actualSeqLengthsQ = AddByteOffset(params.actualSeqLengthsQ,
        static_cast<uint64_t>(batchIdx) * sizeof(int32_t));
    tile.actualSeqLengthsKv = AddByteOffset(params.actualSeqLengthsKv,
        static_cast<uint64_t>(batchIdx) * sizeof(int32_t));

    if (tiling->keyLayout == QSFA_LAYOUT_BSND) {
        const uint64_t keyBatchOffset =
            static_cast<uint64_t>(batchIdx) * tiling->baseParams.seqSize * packedKeyBytes;
        tile.key = AddByteOffset(params.key, keyBatchOffset);
        tile.blockTable = params.blockTable;
    } else {
        tile.key = params.key;
        tile.blockTable = AddByteOffset(params.blockTable,
            static_cast<uint64_t>(batchIdx) * tiling->baseParams.maxBlockNumPerBatch * sizeof(int32_t));
    }

    // value and the standalone scale tensors are ABI-reserved in MLA absorb
    // combine mode. The arch35 implementation reads latent/value and four
    // per-tile scales from the packed key tensor.
    tile.value = params.value;
    tile.workspace = params.workspace;
    tile.s1Idx = s1Idx;
    return true;
}

template <typename Q_T, typename KV_T, typename OUTPUT_T, bool IS_PA>
__aicore__ inline void RunKvQuantSparseFlashAttentionTile(
    const KvQuantSparseFlashAttentionTileParams &params,
    __gm__ KvQuantSparseFlashAttentionTilingDataMla *tiling)
{
    constexpr QSFA_LAYOUT kvLayout = IS_PA ? QSFA_LAYOUT::PA_BSND : QSFA_LAYOUT::BSND;
    using CubeService = BaseApi::QSFAMatmulService<
        Q_T, KV_T, float, OUTPUT_T, false, IS_PA,
        QSFA_LAYOUT::BSND, kvLayout, QSFATemplateMode::CFA_TEMPLATE_MODE, false>;
    using VectorService = BaseApi::QSFAVectorService<
        Q_T, KV_T, float, OUTPUT_T, false, IS_PA,
        QSFA_LAYOUT::BSND, kvLayout, QSFATemplateMode::CFA_TEMPLATE_MODE, false>;
    using CubeBlockType = typename std::conditional<
        g_coreType == AscendC::AIC, CubeService,
        BaseApi::QSFAMatmulServiceDummy<
            Q_T, KV_T, float, OUTPUT_T, false, IS_PA,
            QSFA_LAYOUT::BSND, kvLayout, QSFATemplateMode::CFA_TEMPLATE_MODE, false>>::type;
    using VecBlockType = typename std::conditional<
        g_coreType == AscendC::AIC,
        BaseApi::QSFAVectorServiceDummy<
            Q_T, KV_T, float, OUTPUT_T, false, IS_PA,
            QSFA_LAYOUT::BSND, kvLayout, QSFATemplateMode::CFA_TEMPLATE_MODE, false>,
        VectorService>::type;

    AscendC::TPipe pipe;
    BaseApi::KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType> op;

    // Megakernel args live in GM, while the original arch35 Init interface
    // consumes a core-local tiling-data pointer. Keep the same conversion as
    // the original QSFA entry: AIV copies the tiling struct from GM; AIC gets
    // its scalar parameters from the AIV through SSBUF and does not read it.
#if defined(__DAV_C310_CUBE__)
    const KvQuantSparseFlashAttentionTilingDataMla *__restrict tilingData = nullptr;
#else
    KvQuantSparseFlashAttentionTilingDataMla tilingDataIn;
    CopyTilingDataFromGm(tiling, tilingDataIn);
    const KvQuantSparseFlashAttentionTilingDataMla *__restrict tilingData = &tilingDataIn;
#endif
    op.Init(params.query, params.key, params.value, params.sparseIndices,
        nullptr, nullptr, params.blockTable,
        params.actualSeqLengthsQ, params.actualSeqLengthsKv,
        params.attentionOut, params.workspace, tilingData, &pipe);
#if defined(__DAV_C310_CUBE__)
    op.SetMegakernelDecodeTile(params.s1Idx, false);
#else
    op.SetMegakernelDecodeTile(params.s1Idx, tilingDataIn.reserved1 == 1);
#endif
    op.Process();
    op.ReleaseMegakernelResources();
}

template <typename Q_T, typename KV_T, typename OUTPUT_T>
__aicore__ inline void DispatchKvLayout(
    const KvQuantSparseFlashAttentionTileParams &params,
    __gm__ KvQuantSparseFlashAttentionTilingDataMla *tiling)
{
    if (tiling->keyLayout == QSFA_LAYOUT_PA_BSND) {
        RunKvQuantSparseFlashAttentionTile<Q_T, KV_T, OUTPUT_T, true>(params, tiling);
    } else {
        RunKvQuantSparseFlashAttentionTile<Q_T, KV_T, OUTPUT_T, false>(params, tiling);
    }
}

} // namespace Mega

#endif
