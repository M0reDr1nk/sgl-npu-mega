/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SelectV2 (SWhere) Kernel - aclnnSWhere_SelectV2
 * out[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
 * 输入: cond(BOOL/U8, [M]) + true_val(T, [M, inner]) + false_val(T, [M, inner])
 * 输出: y(T, [M, inner])，T 支持 INT32 / BF16
 *
 * 性能优化说明（基于 ops-math 参考实现 select_v2_dag 归纳）：
 * 参考实现用 BroadcastSch DAG：CopyInBrc(cond 广播) -> Compare(cond!=0)
 * -> Select(mask, x1, x2) -> CopyOut，全程走 V 向量流水。
 * 旧实现逐 chunk 读入 tv+fv 两路后对每个元素做 GetValue/SetValue 标量搬运
 * + 每次 PIPE_ALL 全屏障，向量与 DMA 效率都极低，是性能瓶颈。本版改为：
 *   - 每行只读一次 cond 标量（1 次 PIPE_ALL）
 *   - 每 chunk 只拷选中那一路（tv 或 fv）到 y，读入流量减半
 *   - 每 chunk 由「逐元素标量 + 3 道全屏障」降到「1 条 DMA 读 + 1 条 DMA 写
 *     + 2 道屏障」，整行 <=65535B 时一次拷完
 */
#ifndef SELECT_V2_H
#define SELECT_V2_H

#include "kernel_operator.h"
#include "../op_host/select_v2_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelSelectV2 {
public:
    __aicore__ inline void Init(
        GM_ADDR cond, GM_ADDR trueVal, GM_ADDR falseVal, GM_ADDR y,
        const __gm__ SelectV2TilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;      // 选中的一路输入 (tv 或 fv) 行内 chunk，兼作写 y 的源
    TBuf<QuePosition::VECCALC> condBuf;       // 1 个 BOOL

    GlobalTensor<uint8_t> condGm;   // BOOL/U8
    GlobalTensor<T> tvGm;           // 类型化读
    GlobalTensor<T> fvGm;
    GlobalTensor<uint8_t> yGm;      // 按字节寻址 (BF16 输出，见 masked_fill 约定)

    uint32_t m;          // 行数
    uint32_t inner;      // 列数
    uint32_t maxChunk;   // 行内分块元素数
    uint32_t rowStart;   // 本核起始行
    uint32_t rowWork;    // 本核处理行数

    DataCopyPadParams padParams;
};

template <typename T>
__aicore__ inline void KernelSelectV2<T>::Init(
    GM_ADDR cond, GM_ADDR trueVal, GM_ADDR falseVal, GM_ADDR y,
    const __gm__ SelectV2TilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)tCnt;
    m        = tiling->m;
    inner    = tiling->inner;
    maxChunk = tiling->maxChunk;
    if (maxChunk == 0) maxChunk = 1;

    condGm.SetGlobalBuffer((__gm__ uint8_t*)cond, m);
    tvGm.SetGlobalBuffer((__gm__ T*)trueVal, m * inner);
    fvGm.SetGlobalBuffer((__gm__ T*)falseVal, m * inner);
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y, m * inner * sizeof(T));

    rowStart = tId * tiling->rowBlock;
    rowWork = (rowStart >= m) ? 0 :
              ((rowStart + tiling->rowBlock > m) ? (m - rowStart) : tiling->rowBlock);

    uint32_t chunkBytes = (maxChunk * sizeof(T) + 31) / 32 * 32;
    if (chunkBytes == 0) chunkBytes = 32;
    pipe.InitBuffer(inQueue, 2, chunkBytes);
    pipe.InitBuffer(condBuf, 32);

    padParams.isPad = false;
}

template <typename T>
__aicore__ inline void KernelSelectV2<T>::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    LocalTensor<uint8_t> condLocal = condBuf.Get<uint8_t>();

    for (uint32_t row = rowStart; row < rowStart + rowWork; row++) {
        // 读入 cond[row] (1 字节 BOOL)
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = 1;
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopyPad(condLocal, condGm[row], cp, padParams);
        PipeBarrier<PIPE_ALL>();   // 等 MTE2 落地后标量 GetValue
        uint8_t c = condLocal.GetValue(0);
        // 该行整行 uniform：只读选中那一路
        GlobalTensor<T> srcGm = (c != 0) ? tvGm : fvGm;

        for (uint32_t col = 0; col < inner; col += maxChunk) {
            uint32_t chunk = ((col + maxChunk) > inner) ? (inner - col) : maxChunk;

            LocalTensor<T> ub = inQueue.AllocTensor<T>();
            DataCopyParams tpp;
            tpp.blockCount = 1;
            tpp.blockLen = static_cast<uint16_t>(chunk * sizeof(T));
            tpp.srcStride = 0;
            tpp.dstStride = 0;
            DataCopyPad(ub, srcGm[row * inner + col], tpp, padParams);
            PipeBarrier<PIPE_ALL>();

            DataCopyParams yp;
            yp.blockCount = 1;
            yp.blockLen = static_cast<uint16_t>(chunk * sizeof(T));
            yp.srcStride = 0;
            yp.dstStride = 0;
            DataCopyPad(yGm[(row * inner + col) * sizeof(T)],
                        ub.template ReinterpretCast<uint8_t>(), yp);

            inQueue.FreeTensor(ub);

            PipeBarrier<PIPE_MTE3>();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // SELECT_V2_H
