/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Fused pack + scatter for DSA C8 quantized MLA KV cache (656B/token).
 */
#ifndef PACK_SCATTER_DSA_C8_KV_H
#define PACK_SCATTER_DSA_C8_KV_H

#include "kernel_operator.h"
#include "../op_host/pack_scatter_dsa_c8_kv_tiling.h"

using namespace AscendC;
using namespace mk::operators;

class KernelPackScatterDsaC8Kv {
public:
    __aicore__ inline void Init(
        GM_ADDR latent, GM_ADDR rope, GM_ADDR scale,
        GM_ADDR slotMapping, GM_ADDR kvCache,
        const __gm__ PackScatterDsaC8KvTilingData *tiling,
        uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        numSlots = tiling->numSlots;
        latentBytes = tiling->latentBytes;
        ropeBytes = tiling->ropeBytes;
        scaleBytes = tiling->scaleBytes;
        recordBytes = tiling->recordBytes;
        slotIsI64 = tiling->slotIsI64;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        latentGm.SetGlobalBuffer((__gm__ uint8_t *)latent, static_cast<uint64_t>(rows) * latentBytes);
        ropeGm.SetGlobalBuffer((__gm__ uint8_t *)rope, static_cast<uint64_t>(rows) * ropeBytes);
        scaleGm.SetGlobalBuffer((__gm__ uint8_t *)scale, static_cast<uint64_t>(rows) * scaleBytes);
        slotBytesGm.SetGlobalBuffer((__gm__ uint8_t *)slotMapping,
            static_cast<uint64_t>(rows) * (slotIsI64 ? sizeof(int64_t) : sizeof(int32_t)));
        kvCacheGm.SetGlobalBuffer((__gm__ uint8_t *)kvCache, static_cast<uint64_t>(numSlots) * recordBytes);

        const uint32_t slotBufBytes = AlignUp(rows * (slotIsI64 ? 8u : 4u));
        pipe.InitBuffer(slotsBuf, slotBufBytes);
        pipe.InitBuffer(recordBuf, AlignUp(recordBytes));
    }

    __aicore__ inline void Process()
    {
        if (rows == 0 || blockIdx >= rows) {
            pipe.Destroy();
            return;
        }

        auto localSlotBytes = slotsBuf.Get<uint8_t>();
        const uint32_t slotTotalBytes = rows * (slotIsI64 ? 8u : 4u);
        DataCopyExtParams slotParams{1, slotTotalBytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(localSlotBytes, slotBytesGm, slotParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        auto localSlots64 = slotsBuf.Get<int64_t>();
        auto localSlots32 = slotsBuf.Get<int32_t>();
        auto localRecord = recordBuf.Get<uint8_t>();

        DataCopyExtParams latentParams{1, latentBytes, 0, 0, 0};
        DataCopyExtParams ropeParams{1, ropeBytes, 0, 0, 0};
        DataCopyExtParams scaleParams{1, scaleBytes, 0, 0, 0};
        DataCopyExtParams storeParams{1, recordBytes, 0, 0, 0};

        for (uint32_t row = blockIdx; row < rows; row += blockDim) {
            const int64_t slot = slotIsI64 ? localSlots64.GetValue(row)
                                           : static_cast<int64_t>(localSlots32.GetValue(row));
            if (slot < 0 || static_cast<uint64_t>(slot) >= static_cast<uint64_t>(numSlots)) {
                continue;
            }
            DataCopyPad(localRecord[0], latentGm[static_cast<uint64_t>(row) * latentBytes],
                        latentParams, padParams);
            DataCopyPad(localRecord[latentBytes], ropeGm[static_cast<uint64_t>(row) * ropeBytes],
                        ropeParams, padParams);
            DataCopyPad(localRecord[latentBytes + ropeBytes], scaleGm[static_cast<uint64_t>(row) * scaleBytes],
                        scaleParams, padParams);

            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            DataCopyPad(kvCacheGm[static_cast<uint64_t>(slot) * recordBytes], localRecord, storeParams);

            if (row + blockDim < rows) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        pipe.Destroy();
    }

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kPackScatterDsaC8DmaAlign - 1u) & ~(kPackScatterDsaC8DmaAlign - 1u);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> slotsBuf;
    TBuf<TPosition::VECCALC> recordBuf;

    GlobalTensor<uint8_t> latentGm;
    GlobalTensor<uint8_t> ropeGm;
    GlobalTensor<uint8_t> scaleGm;
    GlobalTensor<uint8_t> slotBytesGm;
    GlobalTensor<uint8_t> kvCacheGm;

    uint32_t rows;
    uint32_t numSlots;
    uint32_t latentBytes;
    uint32_t ropeBytes;
    uint32_t scaleBytes;
    uint32_t recordBytes;
    uint32_t slotIsI64;
    uint32_t blockIdx;
    uint32_t blockDim;
};

#endif  // PACK_SCATTER_DSA_C8_KV_H
