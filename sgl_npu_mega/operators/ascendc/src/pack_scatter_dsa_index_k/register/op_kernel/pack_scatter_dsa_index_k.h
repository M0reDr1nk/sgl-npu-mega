/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Fused index_k (FP8 [rows,128]) and index_k_scale (FP32 [rows,1]) scatter.
 */
#ifndef PACK_SCATTER_DSA_INDEX_K_H
#define PACK_SCATTER_DSA_INDEX_K_H

#include "kernel_operator.h"
#include "../op_host/pack_scatter_dsa_index_k_tiling.h"

using namespace AscendC;
using namespace mk::operators;

class KernelPackScatterDsaIndexK {
public:
    __aicore__ inline void Init(
        GM_ADDR k, GM_ADDR scale, GM_ADDR slotMapping,
        GM_ADDR kCache, GM_ADDR scaleCache,
        const __gm__ PackScatterDsaIndexKTilingData *tiling,
        uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        numSlots = tiling->numSlots;
        kBytes = tiling->kBytes;
        scaleBytes = tiling->scaleBytes;
        slotIsI64 = tiling->slotIsI64;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        const uint64_t slotElemBytes = slotIsI64 ? sizeof(int64_t) : sizeof(int32_t);
        kGm.SetGlobalBuffer((__gm__ uint8_t *)k, static_cast<uint64_t>(rows) * kBytes);
        scaleGm.SetGlobalBuffer((__gm__ uint8_t *)scale, static_cast<uint64_t>(rows) * scaleBytes);
        slotBytesGm.SetGlobalBuffer((__gm__ uint8_t *)slotMapping,
            static_cast<uint64_t>(rows) * slotElemBytes);
        kCacheGm.SetGlobalBuffer((__gm__ uint8_t *)kCache,
            static_cast<uint64_t>(numSlots) * kBytes);
        scaleCacheGm.SetGlobalBuffer((__gm__ uint8_t *)scaleCache,
            static_cast<uint64_t>(numSlots) * scaleBytes);

        pipe.InitBuffer(slotsBuf, AlignUp(rows * static_cast<uint32_t>(slotElemBytes)));
        pipe.InitBuffer(kBuf, AlignUp(kBytes));
        pipe.InitBuffer(scaleBuf, AlignUp(scaleBytes));
    }

    __aicore__ inline void Process()
    {
        if (rows == 0 || blockIdx >= rows) {
            pipe.Destroy();
            return;
        }

        const uint32_t slotElemBytes = slotIsI64 ? 8u : 4u;
        auto localSlotBytes = slotsBuf.Get<uint8_t>();
        const DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(localSlotBytes, slotBytesGm,
                    DataCopyExtParams{1, rows * slotElemBytes, 0, 0, 0}, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        auto localSlots64 = slotsBuf.Get<int64_t>();
        auto localSlots32 = slotsBuf.Get<int32_t>();
        auto localK = kBuf.Get<uint8_t>();
        auto localScale = scaleBuf.Get<uint8_t>();

        const DataCopyExtParams kLoadParams{1, kBytes, 0, 0, 0};
        const DataCopyExtParams scaleLoadParams{1, scaleBytes, 0, 0, 0};
        const DataCopyExtParams kStoreParams{1, kBytes, 0, 0, 0};
        const DataCopyExtParams scaleStoreParams{1, scaleBytes, 0, 0, 0};

        for (uint32_t row = blockIdx; row < rows; row += blockDim) {
            const int64_t slot = slotIsI64 ? localSlots64.GetValue(row)
                                           : static_cast<int64_t>(localSlots32.GetValue(row));
            if (slot < 0 || static_cast<uint64_t>(slot) >= static_cast<uint64_t>(numSlots)) {
                continue;
            }
            // Resolve duplicate slots in input order, even across lanes: the
            // largest row index wins so no two lanes write the same slot.
            bool lastWriter = true;
            for (uint32_t next = row + 1; next < rows; ++next) {
                const int64_t nextSlot =
                    slotIsI64 ? localSlots64.GetValue(next)
                              : static_cast<int64_t>(localSlots32.GetValue(next));
                if (nextSlot == slot) {
                    lastWriter = false;
                    break;
                }
            }
            if (!lastWriter) {
                continue;
            }

            DataCopyPad(localK, kGm[static_cast<uint64_t>(row) * kBytes],
                        kLoadParams, padParams);
            DataCopyPad(localScale, scaleGm[static_cast<uint64_t>(row) * scaleBytes],
                        scaleLoadParams, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            DataCopyPad(kCacheGm[static_cast<uint64_t>(slot) * kBytes], localK, kStoreParams);
            // 4B scales are unaligned; DataCopyPad writes only the row bytes.
            DataCopyPad(scaleCacheGm[static_cast<uint64_t>(slot) * scaleBytes],
                        localScale, scaleStoreParams);

            if (row + blockDim < rows) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kPackScatterDsaIndexKDmaAlign - 1u) &
               ~(kPackScatterDsaIndexKDmaAlign - 1u);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> slotsBuf;
    TBuf<TPosition::VECCALC> kBuf;
    TBuf<TPosition::VECCALC> scaleBuf;

    GlobalTensor<uint8_t> kGm;
    GlobalTensor<uint8_t> scaleGm;
    GlobalTensor<uint8_t> slotBytesGm;
    GlobalTensor<uint8_t> kCacheGm;
    GlobalTensor<uint8_t> scaleCacheGm;

    uint32_t rows;
    uint32_t numSlots;
    uint32_t kBytes;
    uint32_t scaleBytes;
    uint32_t slotIsI64;
    uint32_t blockIdx;
    uint32_t blockDim;
};

#endif  // PACK_SCATTER_DSA_INDEX_K_H
