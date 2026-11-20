#ifndef SCATTER_UPDATE_H
#define SCATTER_UPDATE_H

#include "kernel_operator.h"
#include "../op_host/scatter_update_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelScatterUpdate {
public:
    __aicore__ inline void Init(
        GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
        const __gm__ ScatterUpdateTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void CopyRows(GlobalTensor<T>& dst, uint32_t dstRow,
                                     GlobalTensor<T>& src, uint32_t srcRow, uint32_t rows);

    __aicore__ inline void CopyRow(GlobalTensor<T>& dst, uint32_t dstRow,
                                    GlobalTensor<T>& src, uint32_t srcRow);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TBuf<QuePosition::VECIN> indexBuf;
    GlobalTensor<T> dataGm, yGm, updatesGm;
    GlobalTensor<int64_t> indicesGm;
    
    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t updateRows;
    uint32_t indicesDim;
    uint32_t updateBlockRows;
    uint32_t numCores;
    uint32_t updateStart;
    uint32_t updateWork;
    uint32_t rowBytes;
    uint32_t multipleRows;
    uint32_t isFp8;
    DataCopyPadParams padParams;
};

template <typename T>
__aicore__ inline void KernelScatterUpdate<T>::Init(
    GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
    const __gm__ ScatterUpdateTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    totalRows       = tiling->totalRows;
    rowSize         = tiling->rowSize;
    updateRows      = tiling->updateRows;
    indicesDim      = tiling->indicesDim;
    updateBlockRows = tiling->updateBlockRows;
    numCores        = tiling->numCores;
    isFp8           = tiling->isFp8;

    dataGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
    yGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
    
    indicesGm.SetGlobalBuffer((__gm__ int64_t*)indices, updateRows * indicesDim);
    updatesGm.SetGlobalBuffer((__gm__ T*)updates, updateRows * rowSize);

    updateStart = tId * updateBlockRows;
    if (updateStart >= updateRows) {
        updateWork = 0;
    } else {
        updateWork = (updateStart + updateBlockRows > updateRows) 
            ? (updateRows - updateStart) 
            : updateBlockRows;
    }

    rowBytes = rowSize * sizeof(T);
    multipleRows = 32;
    uint32_t maxChunkBytes = rowBytes * multipleRows;
    if (maxChunkBytes > 65535) multipleRows = 65535 / rowBytes;
    if (multipleRows < 1) multipleRows = 1;

    pipe.InitBuffer(inQueueX, 2, rowBytes * multipleRows);

    uint32_t indicesBytes = updateWork * indicesDim * sizeof(int64_t);
    if (indicesBytes == 0) indicesBytes = 1;
    uint32_t alignedIndicesBytes = (indicesBytes + 31) / 32 * 32;
    pipe.InitBuffer(indexBuf, alignedIndicesBytes);

    padParams.isPad = false;
}

template <typename T>
__aicore__ inline void KernelScatterUpdate<T>::CopyRows(GlobalTensor<T>& dst, uint32_t dstRow,
                                                         GlobalTensor<T>& src, uint32_t srcRow, 
                                                         uint32_t rows)
{
    uint32_t chunkBytes = rowBytes * rows;
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint16_t>(chunkBytes);
    params.srcStride = 0;
    params.dstStride = 0;

    LocalTensor<T> buf = inQueueX.AllocTensor<T>();
    DataCopyPad(buf, src[srcRow * rowSize], params, padParams);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst[dstRow * rowSize], buf, params);
    PipeBarrier<PIPE_MTE3>();
    inQueueX.FreeTensor(buf);
}

template <typename T>
__aicore__ inline void KernelScatterUpdate<T>::CopyRow(GlobalTensor<T>& dst, uint32_t dstRow,
                                                        GlobalTensor<T>& src, uint32_t srcRow)
{
    CopyRows(dst, dstRow, src, srcRow, 1);
}

template <typename T>
__aicore__ inline void KernelScatterUpdate<T>::Process()
{
    if (updateWork == 0) {
        return;
    }

    LocalTensor<int64_t> idxLocal = indexBuf.Get<int64_t>();
    uint32_t indicesBytes = updateWork * indicesDim * sizeof(int64_t);
    DataCopyParams idxParams;
    idxParams.blockCount = 1;
    idxParams.blockLen = static_cast<uint16_t>(indicesBytes);
    idxParams.srcStride = 0;
    idxParams.dstStride = 0;
    DataCopyPad(idxLocal, indicesGm[updateStart * indicesDim], idxParams, padParams);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t i = 0; i < updateWork; i++) {
        uint32_t dstRow = static_cast<uint32_t>(idxLocal.GetValue(i * indicesDim));
        CopyRow(dataGm, dstRow, updatesGm, updateStart + i);
    }
    PipeBarrier<PIPE_ALL>();
}


#endif // SCATTER_UPDATE_H