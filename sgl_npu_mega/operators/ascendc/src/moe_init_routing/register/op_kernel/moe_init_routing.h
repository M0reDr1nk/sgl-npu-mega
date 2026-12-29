/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MoeInitRouting Kernel - stable small-batch expert routing for static A5 capture.
 *
 * Given MX-quantized activations and their E8M0 scales, each route (token,
 * top-k slot) is written to the expert-sorted position determined by
 * ``expert_ids``. The kernel also emits the token-major inverse map consumed by
 * MoeFinalizeRouting and the per-expert token counts consumed by GroupedMatmul.
 */
#ifndef MOE_INIT_ROUTING_H
#define MOE_INIT_ROUTING_H

#include "kernel_operator.h"
#include "../op_host/moe_init_routing_tiling.h"

using namespace AscendC;
using namespace mk::operators;

class KernelMoeInitRouting {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kMoeInitRoutingDmaAlign - 1u) &
               ~(kMoeInitRoutingDmaAlign - 1u);
    }

    __aicore__ inline static void AwaitKeys()
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ inline static void AwaitScalarStores()
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> keysBuf;
    TBuf<TPosition::VECCALC> activationBuf;
    TBuf<TPosition::VECCALC> scaleBuf;
    TBuf<TPosition::VECCALC> inverseBuf;
    TBuf<TPosition::VECCALC> countBuf;

    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> scaleGm;
    GlobalTensor<uint8_t> expandedXGm;
    GlobalTensor<uint8_t> expandedScaleGm;
    GlobalTensor<int32_t> expertIdsGm;
    GlobalTensor<int32_t> inverseGm;
    GlobalTensor<int64_t> countsGm;

    uint32_t rows;
    uint32_t width;
    uint32_t topk;
    uint32_t experts;
    uint32_t routes;
    uint32_t scaleBytes;
    uint32_t groupTile;
    uint32_t blockIdx;
    uint32_t blockDim;
};

__aicore__ inline void KernelMoeInitRouting::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
    GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
    const __gm__ MoeInitRoutingTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    rows = tiling->rows;
    width = tiling->width;
    topk = tiling->topk;
    experts = tiling->experts;
    routes = tiling->routes;
    scaleBytes = tiling->scaleBytes;
    groupTile = tiling->groupTile == 0 ? kMoeInitRoutingGroupTile : tiling->groupTile;
    blockIdx = tId;
    blockDim = tCnt == 0 ? 1 : tCnt;

    xGm.SetGlobalBuffer((__gm__ uint8_t*)x, rows * width);
    scaleGm.SetGlobalBuffer((__gm__ uint8_t*)scale, rows * scaleBytes);
    expertIdsGm.SetGlobalBuffer((__gm__ int32_t*)expertIds, routes);
    expandedXGm.SetGlobalBuffer((__gm__ uint8_t*)expandedX, routes * width);
    expandedScaleGm.SetGlobalBuffer((__gm__ uint8_t*)expandedScale, routes * scaleBytes);
    inverseGm.SetGlobalBuffer((__gm__ int32_t*)inverse, routes);
    countsGm.SetGlobalBuffer((__gm__ int64_t*)counts, experts);

    pipe.InitBuffer(keysBuf, AlignUp(routes * sizeof(int32_t)));
    pipe.InitBuffer(activationBuf, AlignUp(width));
    pipe.InitBuffer(scaleBuf, AlignUp(scaleBytes));
    pipe.InitBuffer(inverseBuf, kMoeInitRoutingDmaAlign);
    pipe.InitBuffer(countBuf, AlignUp(groupTile * sizeof(int64_t)));
}

__aicore__ inline void KernelMoeInitRouting::Process()
{
    if (routes == 0) {
        pipe.Destroy();
        return;
    }

    auto localKeys = keysBuf.Get<int32_t>();
    DataCopy(localKeys, expertIdsGm, routes);
    AwaitKeys();

    auto localInverse = inverseBuf.Get<int32_t>();
    auto localActivation = activationBuf.Get<uint8_t>();
    auto localScale = scaleBuf.Get<uint8_t>();

    // Direct ranking is quadratic in the route count, so run it on the AIV
    // lanes and keep every lane's keys resident in UB.
    for (uint32_t position = blockIdx; position < routes; position += blockDim) {
        const uint32_t token = position / topk;
        DataCopy(localActivation, xGm[token * width], width);
        DataCopy(localScale, scaleGm[token * scaleBytes], scaleBytes);

        const int32_t expert = localKeys.GetValue(position);
        int32_t row = 0;
        for (uint32_t other = 0; other < routes; ++other) {
            const int32_t otherExpert = localKeys.GetValue(other);
            row += otherExpert < expert || (otherExpert == expert && other < position);
        }
        localInverse.SetValue(0, row);
        AwaitScalarStores();
        DataCopyPad(inverseGm[position], localInverse, {1, sizeof(int32_t), 0, 0, 0});

        // Activation and scale are copied UB -> GM; wait for the inbound MTE2
        // copies before reusing the same buffers on the next slice.
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(expandedXGm[row * width], localActivation, width);
        DataCopy(expandedScaleGm[row * scaleBytes], localScale, scaleBytes);
        PipeBarrier<PIPE_ALL>();
    }

    auto localCounts = countBuf.Get<int64_t>();
    for (uint32_t first = blockIdx * groupTile; first < experts;
         first += blockDim * groupTile) {
        int64_t count0 = 0;
        int64_t count1 = 0;
        int64_t count2 = 0;
        int64_t count3 = 0;
        for (uint32_t position = 0; position < routes; ++position) {
            const auto expert = localKeys.GetValue(position);
            count0 += expert == static_cast<int32_t>(first);
            count1 += expert == static_cast<int32_t>(first + 1);
            count2 += expert == static_cast<int32_t>(first + 2);
            count3 += expert == static_cast<int32_t>(first + 3);
        }
        localCounts.SetValue(0, count0);
        localCounts.SetValue(1, count1);
        localCounts.SetValue(2, count2);
        localCounts.SetValue(3, count3);
        AwaitScalarStores();
        DataCopy(countsGm[first], localCounts, groupTile);
        PipeBarrier<PIPE_ALL>();
    }

    pipe.Destroy();
}

class KernelMoeInitRoutingShared {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kMoeInitRoutingDmaAlign - 1u) &
               ~(kMoeInitRoutingDmaAlign - 1u);
    }

    __aicore__ inline static void AwaitKeys()
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ inline static void AwaitScalarStores()
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    template <bool SaveRank>
    __aicore__ inline void Count(uint32_t begin, uint32_t end)
    {
        auto keys = keysBuf.Get<int32_t>();
        auto hist = histBuf.Get<int32_t>();
        auto rank = rankBuf.Get<int32_t>();
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t e = static_cast<uint32_t>(keys.GetValue(i));
            if (e < experts) {
                const int32_t ordinal = hist.GetValue(e);
                hist.SetValue(e, ordinal + 1);
                if constexpr (SaveRank) {
                    rank.SetValue(i, ordinal);
                }
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> keysBuf;
    TBuf<TPosition::VECCALC> histBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> rankBuf;
    TBuf<TPosition::VECCALC> activationBuf;
    TBuf<TPosition::VECCALC> scaleBuf;
    TBuf<TPosition::VECCALC> countBuf;

    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> scaleGm;
    GlobalTensor<uint8_t> expandedXGm;
    GlobalTensor<uint8_t> expandedScaleGm;
    GlobalTensor<int32_t> expertIdsGm;
    GlobalTensor<int32_t> inverseGm;
    GlobalTensor<int64_t> countsGm;

    uint32_t rows;
    uint32_t width;
    uint32_t topk;
    uint32_t experts;
    uint32_t routes;
    uint32_t scaleBytes;
    uint32_t groupTile;
    uint32_t blockIdx;
    uint32_t blockDim;
};

__aicore__ inline void KernelMoeInitRoutingShared::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
    GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
    const __gm__ MoeInitRoutingTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    rows = tiling->rows;
    width = tiling->width;
    topk = tiling->topk;
    experts = tiling->experts;
    routes = tiling->routes;
    scaleBytes = tiling->scaleBytes;
    groupTile = tiling->groupTile == 0 ? kMoeInitRoutingGroupTile : tiling->groupTile;
    blockIdx = tId;
    blockDim = tCnt == 0 ? 1 : tCnt;

    xGm.SetGlobalBuffer((__gm__ uint8_t*)x, rows * width);
    scaleGm.SetGlobalBuffer((__gm__ uint8_t*)scale, rows * scaleBytes);
    expertIdsGm.SetGlobalBuffer((__gm__ int32_t*)expertIds, routes);
    expandedXGm.SetGlobalBuffer((__gm__ uint8_t*)expandedX, routes * width);
    expandedScaleGm.SetGlobalBuffer((__gm__ uint8_t*)expandedScale, routes * scaleBytes);
    inverseGm.SetGlobalBuffer((__gm__ int32_t*)inverse, routes);
    countsGm.SetGlobalBuffer((__gm__ int64_t*)counts, experts);

    pipe.InitBuffer(keysBuf, AlignUp(routes * sizeof(int32_t)));
    pipe.InitBuffer(histBuf, AlignUp(experts * sizeof(int32_t)));
    pipe.InitBuffer(offsetBuf, AlignUp(experts * sizeof(int32_t)));
    pipe.InitBuffer(rankBuf, AlignUp(routes * sizeof(int32_t)));
    pipe.InitBuffer(activationBuf, 2 * AlignUp(width));
    pipe.InitBuffer(scaleBuf, 2 * AlignUp(scaleBytes));
    pipe.InitBuffer(countBuf, AlignUp(experts * sizeof(int64_t)));
}

__aicore__ inline void KernelMoeInitRoutingShared::Process()
{
    if (routes == 0) {
        pipe.Destroy();
        return;
    }

    auto localKeys = keysBuf.Get<int32_t>();
    auto localHist = histBuf.Get<int32_t>();
    auto localOffset = offsetBuf.Get<int32_t>();
    auto localRank = rankBuf.Get<int32_t>();
    DataCopy(localKeys, expertIdsGm, routes);
    Duplicate(localHist, static_cast<int32_t>(0), experts);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    const uint32_t lanes = rows * 8 <= blockDim ? 8 :
        rows * 4 <= blockDim ? 4 : rows * 2 <= blockDim ? 2 : 1;
    const uint32_t groups = blockDim / lanes;
    const uint32_t group = blockIdx / lanes;
    const uint32_t lane = blockIdx % lanes;
    const uint32_t first = group < groups ? rows * group / groups : rows;
    const uint32_t last = group < groups ? rows * (group + 1) / groups : rows;
    const uint32_t begin = first * topk;
    const uint32_t end = last * topk;

    // Keep the original token-major tie order without testing ownership per key.
    AwaitKeys();
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    Count<false>(0, begin);
    Count<true>(begin, end);
    Count<false>(end, routes);
    int32_t prefix = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        localOffset.SetValue(e, prefix);
        prefix += localHist.GetValue(e);
    }
    for (uint32_t pos = begin; pos < end; ++pos) {
        const uint32_t e = static_cast<uint32_t>(localKeys.GetValue(pos));
        localRank.SetValue(pos, e < experts ? localOffset.GetValue(e) + localRank.GetValue(pos) : 0);
    }

    // Each block owns a contiguous interval of four-expert DMA groups.
    auto counts = countBuf.Get<int64_t>();
    const uint32_t countBegin = (experts / groupTile * blockIdx / blockDim) * groupTile;
    const uint32_t countEnd = (experts / groupTile * (blockIdx + 1) / blockDim) * groupTile;
    for (uint32_t e = countBegin; e < countEnd; ++e) {
        counts.SetValue(e - countBegin, static_cast<int64_t>(localHist.GetValue(e)));
    }
    AwaitScalarStores();
    if (countEnd > countBegin) {
        DataCopy(countsGm[countBegin], counts, countEnd - countBegin);
    }
    if (lane == 0 && end > begin) {
        DataCopy(inverseGm[begin], localRank[begin], end - begin);
    }

    // Each iteration owns part of a token.
    const uint32_t iterations = last - first;
    const uint32_t copies = 8 / lanes;
    auto activation = activationBuf.Get<uint8_t>();
    auto scale = scaleBuf.Get<uint8_t>();
    for (uint32_t next = 0; next <= iterations; ++next) {
        // Prefetch the next slot before issuing any of this token's scatter stores.
        if (next < iterations) {
            const auto ready = (next & 1) ? EVENT_ID1 : EVENT_ID0;
            const uint32_t token = first + next;
            if (next >= 2) {
                WaitFlag<HardEvent::MTE3_MTE2>(ready);
            }
            DataCopy(activation[(next & 1) * width], xGm[token * width], width);
            DataCopy(scale[(next & 1) * scaleBytes], scaleGm[token * scaleBytes], scaleBytes);
            SetFlag<HardEvent::MTE2_MTE3>(ready);
        }
        if (next == 0) {
            continue;
        }
        const uint32_t i = next - 1;
        const uint32_t pos = (first + i) * 8 + lane * copies;
        const auto event = (i & 1) ? EVENT_ID1 : EVENT_ID0;
        auto data = activation[(i & 1) * width];
        auto mx = scale[(i & 1) * scaleBytes];
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        for (uint32_t j = 0; j < copies; ++j) {
            const uint32_t row = localRank.GetValue(pos + j);
            DataCopy(expandedXGm[row * width], data, width);
            DataCopy(expandedScaleGm[row * scaleBytes], mx, scaleBytes);
        }
        if (i + 2 < iterations) {
            SetFlag<HardEvent::MTE3_MTE2>(event);
        }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
}

__aicore__ inline void RunMoeInitRouting(
    GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
    GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
    const __gm__ MoeInitRoutingTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    if (tiling->shareRows != 0) {
        KernelMoeInitRoutingShared op;
        op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelMoeInitRouting op;
        op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        op.Process();
    }
}

#endif  // MOE_INIT_ROUTING_H
