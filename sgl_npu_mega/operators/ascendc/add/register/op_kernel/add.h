#ifndef ADD_H
#define ADD_H

#include "kernel_operator.h"
#include "../op_host/add_tiling.h"

using namespace AscendC;

template <typename T>
class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const __gm__ AddOpTilingData* tiling,
                                uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX1, inQueueX2;
    TQue<QuePosition::VECOUT, 2> outQueueY;

    GlobalTensor<T> x1Gm, x2Gm, yGm;
    uint32_t numRow, numCol, blockRows, x2Broadcast, rowWork, rowStart;
    uint32_t ubFactor;
};

template <typename T>
__aicore__ inline void KernelAdd<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const __gm__ AddOpTilingData* tiling,
                                          uint16_t tId, uint16_t tCnt)
{
    numRow = tiling->numRow;
    numCol = tiling->numCol;
    blockRows = tiling->blockRows;
    x2Broadcast = tiling->x2Broadcast;  // 0=普通, 1=[1,N]广播, 2=[N]一维广播

    rowStart = tId * blockRows;

    if (rowStart >= numRow) {
        rowWork = 0;
        return;
    } else {
        rowWork = (rowStart + blockRows > numRow) ? (numRow - rowStart) : blockRows;
    }

    ubFactor = numCol;

    x1Gm.SetGlobalBuffer((__gm__ T*)x1 + rowStart * numCol, rowWork * numCol);
    yGm.SetGlobalBuffer((__gm__ T*)y + rowStart * numCol, rowWork * numCol);

    if (x2Broadcast == 0) {
        x2Gm.SetGlobalBuffer((__gm__ T*)x2 + rowStart * numCol, rowWork * numCol);
    } else {
        x2Gm.SetGlobalBuffer((__gm__ T*)x2, numCol);
    }

    uint32_t alignedBytes = (ubFactor * sizeof(T) + 31) / 32 * 32;

    pipe.InitBuffer(inQueueX1, 2, alignedBytes);
    pipe.InitBuffer(inQueueX2, 2, alignedBytes);
    pipe.InitBuffer(outQueueY, 2, alignedBytes);
}

template <typename T>
__aicore__ inline void KernelAdd<T>::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    for (uint32_t r = 0; r < rowWork; r++) {

        uint32_t currChunkElements = numCol;
        uint32_t gmOffset = r * numCol;

        LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
        LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

        DataCopy(x1Local, x1Gm[gmOffset], currChunkElements);

        if (x2Broadcast == 0) {
            DataCopy(x2Local, x2Gm[gmOffset], currChunkElements);
        } else {
            DataCopy(x2Local, x2Gm, currChunkElements);
        }

        PipeBarrier<PIPE_ALL>();
        Add(yLocal, x1Local, x2Local, currChunkElements);
        PipeBarrier<PIPE_ALL>();

        DataCopy(yGm[gmOffset], yLocal, currChunkElements);

        inQueueX1.FreeTensor(x1Local);
        inQueueX2.FreeTensor(x2Local);
        outQueueY.FreeTensor(yLocal);

        PipeBarrier<PIPE_MTE3>();
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // ADD_H