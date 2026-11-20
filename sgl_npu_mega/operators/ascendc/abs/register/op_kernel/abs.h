#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "../op_host/abs_tiling.h"

using namespace AscendC;
using namespace mk::operators;

constexpr uint32_t MAX_CHUNK = 2048;

template <typename T>
class KernelAbs {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ AbsTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueY;
    GlobalTensor<T> xGm, yGm;
    uint32_t totalRows, rowSize, blockRows;
    uint32_t rowStart, rowWork;
};

template <typename T>
__aicore__ inline void KernelAbs<T>::Init(
    GM_ADDR x, GM_ADDR y,
    const __gm__ AbsTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    totalRows = tiling->totalRows;
    rowSize   = tiling->rowSize;
    blockRows = tiling->blockRows;

    xGm.SetGlobalBuffer((__gm__ T*)x, totalRows * rowSize);
    yGm.SetGlobalBuffer((__gm__ T*)y, totalRows * rowSize);

    rowStart = tId * blockRows;
    if (rowStart >= totalRows) {
        rowWork = 0;
    } else {
        rowWork = (rowStart + blockRows > totalRows) 
            ? (totalRows - rowStart) 
            : blockRows;
    }

    uint32_t chunkSize = (rowSize < MAX_CHUNK) ? rowSize : MAX_CHUNK;
    uint32_t alignedBytes = (chunkSize * sizeof(T) + 31) / 32 * 32;
    pipe.InitBuffer(inQueueX, 2, alignedBytes);
    pipe.InitBuffer(outQueueY, 2, alignedBytes);
}

template <typename T>
__aicore__ inline void KernelAbs<T>::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    for (uint32_t r = 0; r < rowWork; r++) {
        uint32_t row = rowStart + r;
        uint32_t remain = rowSize;

        for (uint32_t offset = 0; offset < rowSize; offset += MAX_CHUNK) {
            uint32_t chunkSize = (remain > MAX_CHUNK) ? MAX_CHUNK : remain;
            remain -= chunkSize;

            uint32_t alignedLen = (chunkSize + 7) / 8 * 8;

            LocalTensor<T> bufX = inQueueX.AllocTensor<T>();
            DataCopy(bufX, xGm[row * rowSize + offset], alignedLen);
            inQueueX.EnQue(bufX);

            LocalTensor<T> readyBufX = inQueueX.DeQue<T>();
            LocalTensor<T> bufY = outQueueY.AllocTensor<T>();
            Abs(bufY, readyBufX, alignedLen);
            inQueueX.FreeTensor(readyBufX);
            outQueueY.EnQue(bufY);

            LocalTensor<T> readyBufY = outQueueY.DeQue<T>();
            DataCopy(yGm[row * rowSize + offset], readyBufY, alignedLen);
            outQueueY.FreeTensor(readyBufY);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // ABS_H