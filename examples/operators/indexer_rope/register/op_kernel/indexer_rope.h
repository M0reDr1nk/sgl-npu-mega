#pragma once

#include "kernel_operator.h"
#include "../op_host/indexer_rope_tiling.h"
#include "arch35/indexer_rope_interleave.h"

namespace indexer_rope_kernel {
using namespace AscendC;

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kBufferNum = 1;

class KernelIndexerRope {
public:
    __aicore__ inline void Init(
        GM_ADDR position,
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR cosSinCache,
        GM_ADDR queryOut,
        GM_ADDR keyOut,
        const __gm__ mk::operators::IndexerRopeTilingData *tiling,
        uint32_t tileId)
    {
        numTokens_ = tiling->numTokens;
        numQHeads_ = tiling->numQHeads;
        numKHeads_ = tiling->numKHeads;
        queryStride_ = tiling->queryStride;
        keyStride_ = tiling->keyStride;
        cacheStride_ = tiling->cacheStride;
        tileId_ = tileId;

        positionGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(position));
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(query));
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(key));
        cacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cosSinCache));
        queryOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(queryOut));
        keyOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(keyOut));

        pipe_.InitBuffer(xQueue_, kBufferNum, kHeadDim * sizeof(bfloat16_t));
        // arch35 DIST_UNPACK_B16 may fetch a full vector even with a 32-lane
        // mask.  Keep one full head of UB storage behind the compact 64-value
        // cache row so the sin load cannot cross the allocated buffer.
        pipe_.InitBuffer(cacheQueue_, kBufferNum, kHeadDim * sizeof(bfloat16_t));
        pipe_.InitBuffer(yQueue_, kBufferNum, kHeadDim * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        if (tileId_ >= numTokens_) {
            return;
        }

        const int64_t position = positionGm_.GetValue(tileId_);

        LocalTensor<bfloat16_t> compactCosSin = cacheQueue_.AllocTensor<bfloat16_t>();
        DataCopyExtParams cacheCopy{
            1, static_cast<uint32_t>(kRopeDim * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padParams{
            false, 0, 0, static_cast<bfloat16_t>(0)};
        DataCopyPad(
            compactCosSin,
            cacheGm_[static_cast<uint64_t>(position) * cacheStride_],
            cacheCopy,
            padParams);
        cacheQueue_.EnQue(compactCosSin);
        compactCosSin = cacheQueue_.DeQue<bfloat16_t>();

        const uint64_t queryBase = tileId_ * queryStride_;
        const uint64_t keyBase = tileId_ * keyStride_;
        for (uint64_t head = 0; head < numQHeads_; ++head) {
            ProcessHead(
                queryGm_[queryBase + head * kHeadDim],
                queryOutGm_[queryBase + head * kHeadDim],
                compactCosSin);
        }
        for (uint64_t head = 0; head < numKHeads_; ++head) {
            ProcessHead(
                keyGm_[keyBase + head * kHeadDim],
                keyOutGm_[keyBase + head * kHeadDim],
                compactCosSin);
        }

        cacheQueue_.FreeTensor(compactCosSin);
    }

private:
    __aicore__ inline void ProcessHead(
        GlobalTensor<bfloat16_t> input,
        GlobalTensor<bfloat16_t> output,
        const LocalTensor<bfloat16_t> &compactCosSin)
    {
        LocalTensor<bfloat16_t> x = xQueue_.AllocTensor<bfloat16_t>();
        DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(kHeadDim * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padParams{
            false, 0, 0, static_cast<bfloat16_t>(0)};
        DataCopyPad(x, input, copyParams, padParams);
        xQueue_.EnQue(x);
        x = xQueue_.DeQue<bfloat16_t>();

        LocalTensor<bfloat16_t> y = yQueue_.AllocTensor<bfloat16_t>();
        arch35::InterleaveModeVF(x, compactCosSin, y);
        xQueue_.FreeTensor(x);
        yQueue_.EnQue(y);

        y = yQueue_.DeQue<bfloat16_t>();
        DataCopyPad(output, y, copyParams);
        yQueue_.FreeTensor(y);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, kBufferNum> xQueue_;
    TQue<QuePosition::VECIN, kBufferNum> cacheQueue_;
    TQue<QuePosition::VECOUT, kBufferNum> yQueue_;
    GlobalTensor<int64_t> positionGm_;
    GlobalTensor<bfloat16_t> queryGm_;
    GlobalTensor<bfloat16_t> keyGm_;
    GlobalTensor<bfloat16_t> cacheGm_;
    GlobalTensor<bfloat16_t> queryOutGm_;
    GlobalTensor<bfloat16_t> keyOutGm_;
    uint64_t numTokens_ = 0;
    uint64_t numQHeads_ = 0;
    uint64_t numKHeads_ = 0;
    uint64_t queryStride_ = 0;
    uint64_t keyStride_ = 0;
    uint64_t cacheStride_ = 0;
    uint32_t tileId_ = 0;
};

} // namespace indexer_rope_kernel
