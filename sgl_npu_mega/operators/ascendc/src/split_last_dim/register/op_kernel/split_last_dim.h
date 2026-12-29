#pragma once

#include "kernel_operator.h"
#include "../op_host/split_last_dim_tiling.h"

namespace mk::operators {

using namespace AscendC;

class KernelSplitLastDim {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR first, GM_ADDR second,
        const __gm__ SplitLastDimTilingData *tiling,
        uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        totalBytes = tiling->totalBytes;
        firstBytes = tiling->firstBytes;
        secondBytes = tiling->secondBytes;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        rowStart = static_cast<uint32_t>(
            (static_cast<uint64_t>(rows) * blockIdx) / blockDim);
        rowEnd = static_cast<uint32_t>(
            (static_cast<uint64_t>(rows) * (blockIdx + 1)) / blockDim);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(x),
                            static_cast<uint64_t>(rows) * totalBytes);
        firstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(first),
                                static_cast<uint64_t>(rows) * firstBytes);
        secondGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(second),
                                 static_cast<uint64_t>(rows) * secondBytes);

        maxChunk = kSplitLastDimUbHalfBytes / totalBytes;
        if (maxChunk == 0) {
            maxChunk = 1;
        }
        const uint32_t myRows = rowEnd > rowStart ? (rowEnd - rowStart) : 0;
        if (myRows > 0 && maxChunk > myRows) {
            maxChunk = myRows;
        }
        slotBytes = maxChunk * totalBytes;
        if (myRows > 0) {
            pipe.InitBuffer(inBuf, 2 * slotBytes);
        }
    }

    __aicore__ inline void Process()
    {
        if (rowStart >= rowEnd) {
            pipe.Destroy();
            return;
        }
        const uint32_t myRows = rowEnd - rowStart;
        const uint32_t numChunks = (myRows + maxChunk - 1) / maxChunk;
        auto buf = inBuf.Get<uint8_t>();

        for (uint32_t next = 0; next <= numChunks; ++next) {
            if (next < numChunks) {
                const uint32_t cStart = rowStart + next * maxChunk;
                const uint32_t cRows = (cStart + maxChunk <= rowEnd)
                    ? maxChunk : (rowEnd - cStart);
                const auto ready = (next & 1U) ? EVENT_ID1 : EVENT_ID0;
                if (next >= 2U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(ready);
                }
                DataCopy(
                    buf[(next & 1U) * slotBytes],
                    xGm[static_cast<uint64_t>(cStart) * totalBytes],
                    cRows * totalBytes);
                SetFlag<HardEvent::MTE2_MTE3>(ready);
            }
            if (next == 0) {
                continue;
            }
            const uint32_t p = next - 1;
            const uint32_t pStart = rowStart + p * maxChunk;
            const uint32_t pRows = (pStart + maxChunk <= rowEnd)
                ? maxChunk : (rowEnd - pStart);
            const auto ev = (p & 1U) ? EVENT_ID1 : EVENT_ID0;
            const uint32_t pOff = (p & 1U) * slotBytes;
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            for (uint32_t k = 0; k < pRows; ++k) {
                const uint32_t rowIdx = pStart + k;
                const uint32_t rowOff = pOff + k * totalBytes;
                DataCopy(firstGm[static_cast<uint64_t>(rowIdx) * firstBytes],
                         buf[rowOff], firstBytes);
                DataCopy(secondGm[static_cast<uint64_t>(rowIdx) * secondBytes],
                         buf[rowOff + firstBytes], secondBytes);
            }
            if (p + 2U < numChunks) {
                SetFlag<HardEvent::MTE3_MTE2>(ev);
            }
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf;
    GlobalTensor<uint8_t> xGm;
    GlobalTensor<uint8_t> firstGm;
    GlobalTensor<uint8_t> secondGm;
    uint32_t rows{0};
    uint32_t totalBytes{0};
    uint32_t firstBytes{0};
    uint32_t secondBytes{0};
    uint32_t blockIdx{0};
    uint32_t blockDim{1};
    uint32_t rowStart{0};
    uint32_t rowEnd{0};
    uint32_t maxChunk{1};
    uint32_t slotBytes{0};
};

}  // namespace mk::operators
