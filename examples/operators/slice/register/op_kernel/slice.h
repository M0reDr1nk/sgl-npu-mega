#ifndef SLICE_H
#define SLICE_H

#include "kernel_operator.h"
#include "../op_host/slice_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelSlice {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y1, GM_ADDR y2,
        const __gm__ SliceTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopySlice(
        GlobalTensor<T>& dst,
        GlobalTensor<T>& src,
        uint32_t dstCols,
        uint32_t srcOffset,
        uint32_t row,
        uint32_t rows,
        uint32_t totalDstRows);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueY1;
    TQue<QuePosition::VECOUT, 2> outQueueY2;

    GlobalTensor<T> xGm, y1Gm, y2Gm;
    uint32_t totalRows, xColStride, splitLen1, splitLen2;
    uint32_t blockRows, rowWork, rowStart;
    uint32_t ubFactor;
};

template <typename T>
__aicore__ inline void KernelSlice<T>::Init(
    GM_ADDR x, GM_ADDR y1, GM_ADDR y2,
    const __gm__ SliceTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    totalRows    = tiling->totalRows;
    xColStride   = tiling->xColStride;
    blockRows    = tiling->blockRows;
    splitLen1    = tiling->splitLen1;
    splitLen2    = tiling->splitLen2;

    rowStart = tId * blockRows;
    if (rowStart >= totalRows) {
        rowWork = 0;
        return;
    }
    rowWork = (rowStart + blockRows > totalRows) ? (totalRows - rowStart) : blockRows;

    ubFactor = 2048;

    xGm.SetGlobalBuffer((__gm__ T*)x, totalRows * xColStride);
    y1Gm.SetGlobalBuffer((__gm__ T*)y1, totalRows * splitLen1);
    y2Gm.SetGlobalBuffer((__gm__ T*)y2, totalRows * splitLen2);

    uint32_t alignedBytes = (ubFactor * sizeof(T) + 31) / 32 * 32;
    pipe.InitBuffer(inQueueX, 2, alignedBytes);
    pipe.InitBuffer(outQueueY1, 2, alignedBytes);
    pipe.InitBuffer(outQueueY2, 2, alignedBytes);
}

template <typename T>
__aicore__ inline void KernelSlice<T>::CopySlice(
    GlobalTensor<T>& dst,
    GlobalTensor<T>& src,
    uint32_t dstCols,
    uint32_t srcOffset,
    uint32_t row,
    uint32_t rows,
    uint32_t totalDstRows)
{
    (void)rows;
    (void)totalDstRows;
    
    uint32_t totalChunks = (dstCols + ubFactor - 1) / ubFactor;
    
    for (uint32_t j = 0; j < totalChunks; j++) {
        uint32_t currChunk = (j + 1 == totalChunks) 
            ? (dstCols - j * ubFactor) 
            : ubFactor;

        uint32_t srcGmOffset = row * xColStride + srcOffset + j * ubFactor;
        uint32_t dstGmOffset = row * dstCols + j * ubFactor;

        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopy(xLocal, src[srcGmOffset], currChunk);
        PipeBarrier<PIPE_MTE2>();
        DataCopy(dst[dstGmOffset], xLocal, currChunk);
        PipeBarrier<PIPE_MTE3>();
        inQueueX.FreeTensor(xLocal);
    }
}

template <typename T>
__aicore__ inline void KernelSlice<T>::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    for (uint32_t r = 0; r < rowWork; r++) {
        uint32_t row = rowStart + r;

        CopySlice(y1Gm, xGm, splitLen1, 0, row, 1, totalRows);

        CopySlice(y2Gm, xGm, splitLen2, splitLen1, row, 1, totalRows);
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // SLICE_H