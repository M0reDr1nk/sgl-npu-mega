/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Index Kernel - aclnnIndex_IndexAiCore_Index
 * y[m][...] = x[indices[m]][...]   (对 x 第 0 维做 index_select / 高级索引)
 * 输入: x(INT32/BF16, [D, inner]) + indices(INT32/INT64, [M])
 * 输出: y(与 x 同 dtype, [M, inner])
 *
 * 说明: 纯 DMA 流水 (MTE2 读入 + MTE3 写出)，按输出行切分，行内大 inner 分块。
 * 遵循仓库约定: 用 AllocTensor/FreeTensor + 显式 PipeBarrier，不用 TQue 的
 * EnQue/DeQue 隐式 V 同步 (见 memory: add/index/scatter_update)。
 * dimSize/inner 全部来自 x 的 static shape (tiling)，不再需要 indexed_sizes/strides 输入。
 */
#ifndef INDEX_H
#define INDEX_H

#include "kernel_operator.h"
#include "../op_host/index_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T, typename IDX_T>
class KernelIndex {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR yBefore,
        const __gm__ IndexTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX;   // 单块行数据缓冲 (MTE2 读入)
    TQue<QuePosition::VECOUT, 1> outQueueY; // +1 结果缓冲 (V pipe 产出后 MTE3 写出)
    TBuf<QuePosition::VECCALC> indexBuf;    // 本核 indices 块

    GlobalTensor<uint8_t> xGm;      // 按字节寻址
    GlobalTensor<IDX_T> indicesGm;
    GlobalTensor<uint8_t> yGm;      // 按字节寻址 (+1 后的结果, 仅 INT32)
    GlobalTensor<uint8_t> yBeforeGm; // 按字节寻址 (+1 前的原始结果, 仅 INT32)

    uint64_t dimSize;
    uint64_t inner;
    uint64_t mStart;                // 本核输出行起始 (全局行号)
    uint64_t rows;                  // 本核输出行数
    uint64_t maxChunk;              // 行内分块元素数
    uint64_t idxChunkRows;          // indices 单次拷入行数 (受 blockLen uint16 限制)
    uint32_t supportNegative;

    DataCopyPadParams padParams;
};

template <typename T, typename IDX_T>
__aicore__ inline void KernelIndex<T, IDX_T>::Init(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR yBefore,
    const __gm__ IndexTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)tCnt;
    dimSize = tiling->dimSize;
    inner = tiling->inner;
    maxChunk = tiling->maxChunk;
    supportNegative = tiling->supportNegative;

    mStart = static_cast<uint64_t>(tId) * tiling->perCoreElements;
    rows = (mStart >= tiling->mSize) ? 0 : ((mStart + tiling->perCoreElements > tiling->mSize)
                                                 ? (tiling->mSize - mStart)
                                                 : tiling->perCoreElements);

    // indices 分块: 单次拷入行数受 blockLen(uint16) 限制
    idxChunkRows = 65535 / sizeof(IDX_T);
    if (idxChunkRows > rows) idxChunkRows = rows;
    if (idxChunkRows == 0) idxChunkRows = 1;

    xGm.SetGlobalBuffer((__gm__ uint8_t*)x);
    indicesGm.SetGlobalBuffer((__gm__ IDX_T*)indices);
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y);
    yBeforeGm.SetGlobalBuffer((__gm__ uint8_t*)yBefore);

    // 行数据缓冲: 单块 = maxChunk 个 T(字节对齐)
    uint64_t elemBytes = sizeof(T);
    uint64_t rowBytes = ((maxChunk * elemBytes + 31) / 32) * 32;
    if (rowBytes == 0) rowBytes = 32;
    pipe.InitBuffer(inQueueX, 1, static_cast<uint32_t>(rowBytes));
    // +1 结果缓冲: 单块 = maxChunk 个 T(字节对齐, 仅 INT32 使用)
    pipe.InitBuffer(outQueueY, 1, static_cast<uint32_t>(rowBytes));
    // indices 块: idxChunkRows 个 IDX_T(字节对齐)
    uint64_t idxBytes = ((idxChunkRows * sizeof(IDX_T) + 31) / 32) * 32;
    pipe.InitBuffer(indexBuf, static_cast<uint32_t>(idxBytes));

    padParams.isPad = false;
}

template <typename T, typename IDX_T>
__aicore__ inline void KernelIndex<T, IDX_T>::Process()
{
    if (rows == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // 逐 indices 分块: 拷入一块 indices (MTE2)，再处理该块内的输出行
    for (uint64_t base = 0; base < rows; base += idxChunkRows) {
        uint64_t subRows = (base + idxChunkRows > rows) ? (rows - base) : idxChunkRows;
        uint64_t subBase = base;   // 本块相对本核起始的行偏移

        // 1. 拷入 indices 块 (MTE2)
        LocalTensor<IDX_T> idxUb = indexBuf.Get<IDX_T>();
        DataCopyParams sp;
        sp.blockCount = 1;
        sp.blockLen = static_cast<uint16_t>(subRows * sizeof(IDX_T));
        sp.srcStride = 0;
        sp.dstStride = 0;
        DataCopyPad(idxUb, indicesGm[mStart + subBase], sp, padParams);
        PipeBarrier<PIPE_ALL>();

        // 2. 逐输出行: y[g_row][:] = x[idx][:]
        for (uint64_t r = 0; r < subRows; r++) {
            IDX_T raw = idxUb.GetValue(static_cast<int32_t>(r));
            int64_t idx = static_cast<int64_t>(raw);
            if (supportNegative != 0 && idx < 0) {
                idx += static_cast<int64_t>(dimSize);
            }
            // 越界行: 跳过 (不写 y)，后续可扩展为报错
            if (idx < 0 || idx >= static_cast<int64_t>(dimSize)) {
                continue;
            }

            uint64_t gRow = mStart + subBase + r;
            uint64_t srcRowBase = static_cast<uint64_t>(idx) * inner;
            uint64_t dstRowBase = gRow * inner;
            uint64_t remain = inner;
            for (uint64_t col = 0; col < inner; col += maxChunk) {
                uint64_t chunk = (remain > maxChunk) ? maxChunk : remain;
                remain -= chunk;

                uint16_t chunkBytes = static_cast<uint16_t>(chunk * sizeof(T));
                DataCopyParams p;
                p.blockCount = 1;
                p.blockLen = chunkBytes;
                p.srcStride = 0;
                p.dstStride = 0;

                LocalTensor<T> buf = inQueueX.AllocTensor<T>();
                // xGm/yGm/yBeforeGm 按字节寻址，buf 也 reinterpret 成 uint8，保证
                // DataCopyPad 两侧元素类型一致（3 参写出、4 参读入均要求匹配，
                // 见 tensor_move/fill）。
                DataCopyPad(buf.template ReinterpretCast<uint8_t>(),
                            xGm[(srcRowBase + col) * sizeof(T)], p, padParams);
                PipeBarrier<PIPE_ALL>();
                // INT32 分支: yBefore 直接写出 buf 的原始值; y 走 V pipe 加 1 后经
                // VECOUT 队列写出 (+1 是 V 矢量指令, 必须先 EnQue/DeQue 同步再 MTE3,
                // 否则 MTE3 读到的可能是加 1 前的旧数据)。BF16 分支纯拷贝单输出。
                if constexpr (sizeof(T) == sizeof(int32_t)) {
                    DataCopyPad(yBeforeGm[(dstRowBase + col) * sizeof(T)],
                                buf.template ReinterpretCast<uint8_t>(), p);
                    PipeBarrier<PIPE_MTE3>();
                    LocalTensor<T> yBuf = outQueueY.AllocTensor<T>();
                    Adds(yBuf, buf, static_cast<T>(1), chunk);
                    outQueueY.EnQue(yBuf);
                    LocalTensor<T> yOut = outQueueY.DeQue<T>();
                    DataCopyPad(yGm[(dstRowBase + col) * sizeof(T)],
                                yOut.template ReinterpretCast<uint8_t>(), p);
                    PipeBarrier<PIPE_MTE3>();
                    outQueueY.FreeTensor(yOut);
                } else {
                    DataCopyPad(yGm[(dstRowBase + col) * sizeof(T)],
                                buf.template ReinterpretCast<uint8_t>(), p);
                    PipeBarrier<PIPE_MTE3>();
                }
                inQueueX.FreeTensor(buf);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // INDEX_H
