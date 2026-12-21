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

#endif  // MOE_INIT_ROUTING_H
