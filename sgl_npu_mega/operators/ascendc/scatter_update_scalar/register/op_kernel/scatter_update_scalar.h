/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ScatterUpdateScalar Kernel - indices 为一个数（attr 标量），选中 data 第一维
 * 一行，把 updates 单行 [1,N] 整行替换进 data[index, :]。
 * 支持 FP32/BF16/INT8/INT32/INT64/FP8（模板化，按 tiling->dtypeKey 分派）。
 */
#ifndef SCATTER_UPDATE_SCALAR_H
#define SCATTER_UPDATE_SCALAR_H

#include "kernel_operator.h"
#include "../op_host/scatter_update_scalar_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelScatterUpdateScalar {
public:
    __aicore__ inline void Init(
        GM_ADDR data, GM_ADDR updates, GM_ADDR y,
        const __gm__ ScatterUpdateScalarTilingData* tiling,
        uint16_t tId, uint16_t tCnt);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyRow(GlobalTensor<T>& dst, uint32_t dstRow,
                                   GlobalTensor<T>& src, uint32_t srcRow);

    GlobalTensor<T> dataGm;
    GlobalTensor<T> updatesGm;   // 单行 [1, N]
    GlobalTensor<T> yGm;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;

    int64_t  index;             // 标量索引（attr）
    uint32_t totalRows;         // M
    uint32_t rowSize;           // N
    uint32_t rowBytes;          // N * sizeof(T)
    uint32_t multipleRows;      // 单次 DMA 可拷的最大行数（<65535 字节）
};

template <typename T>
__aicore__ inline void KernelScatterUpdateScalar<T>::Init(
    GM_ADDR data, GM_ADDR updates, GM_ADDR y,
    const __gm__ ScatterUpdateScalarTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)tId;
    (void)tCnt;
    totalRows = tiling->totalRows;
    rowSize   = tiling->rowSize;
    index     = tiling->index;

    dataGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
    updatesGm.SetGlobalBuffer((__gm__ T*)updates, rowSize);
    yGm.SetGlobalBuffer((__gm__ T*)y, totalRows * rowSize);

    rowBytes = rowSize * sizeof(T);
    multipleRows = 32;
    uint32_t maxChunkBytes = rowBytes * multipleRows;
    if (maxChunkBytes > 65535) multipleRows = 65535 / rowBytes;
    if (multipleRows < 1) multipleRows = 1;

    pipe.InitBuffer(inQueueX, 2, rowBytes * multipleRows);
}

template <typename T>
__aicore__ inline void KernelScatterUpdateScalar<T>::CopyRow(
    GlobalTensor<T>& dst, uint32_t dstRow,
    GlobalTensor<T>& src, uint32_t srcRow)
{
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint16_t>(rowBytes);
    params.srcStride = 0;
    params.dstStride = 0;

    LocalTensor<T> buf = inQueueX.AllocTensor<T>();
    DataCopyPadParams padParams;
    padParams.isPad = false;
    DataCopyPad(buf, src[srcRow * rowSize], params, padParams);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst[dstRow * rowSize], buf, params);
    PipeBarrier<PIPE_MTE3>();
    inQueueX.FreeTensor(buf);
}

template <typename T>
__aicore__ inline void KernelScatterUpdateScalar<T>::Process()
{
    // 负索引回绕：-1 → totalRows-1（与 index 算子约定一致）
    int64_t idx = index;
    if (idx < 0) idx += totalRows;
    uint32_t dstRow = static_cast<uint32_t>(idx);

    // The graph memory planner is allowed to allocate a distinct output
    // buffer even when eager capture used aliasing storage.  Preserve all
    // untouched rows explicitly, then apply the selected-row update to y.
    for (uint32_t row = 0; row < totalRows; ++row) {
        CopyRow(yGm, row, dataGm, row);
    }
    CopyRow(yGm, dstRow, updatesGm, 0);
    PipeBarrier<PIPE_ALL>();
}

#endif // SCATTER_UPDATE_SCALAR_H
