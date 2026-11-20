/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MaskedFill Kernel - aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill
 * y[i][j] = mask[i] ? value : x[i][j]   输入 x/mask/value, 输出 y (BF16)
 *
 * mask 为 BOOL(uint8), [M,1] 沿最后一维广播; value 为标量 BF16。
 * 遵循仓库约定: 用 AllocTensor/FreeTensor + 显式 PipeBarrier (见 memory: index/add)。
 */
#ifndef MASKED_FILL_H
#define MASKED_FILL_H

#include "kernel_operator.h"
#include "../op_host/masked_fill_tiling.h"

using namespace AscendC;
using namespace mk::operators;

class KernelMaskedFill {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR value, GM_ADDR y,
        const __gm__ MaskedFillTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;     // bfloat16 行块
    TQue<QuePosition::VECOUT, 2> outQueueY;   // bfloat16 行块
    TBuf<QuePosition::VECCALC> valueBuf;      // bfloat16 标量
    TBuf<QuePosition::VECCALC> maskBuf;       // uint8 标量 (1 个)

    GlobalTensor<uint8_t>    xGm;      // 按字节寻址
    GlobalTensor<uint8_t>    maskGm;
    GlobalTensor<bfloat16_t> valueGm;
    GlobalTensor<uint8_t>    yGm;      // 按字节寻址

    uint32_t numRows;
    uint32_t inner;
    uint32_t rowStart;      // 本核起始行
    uint32_t rowWork;       // 本核行数
    uint32_t maxChunk;

    DataCopyPadParams padParams;
};

__aicore__ inline void KernelMaskedFill::Init(
    GM_ADDR x, GM_ADDR mask, GM_ADDR value, GM_ADDR y,
    const __gm__ MaskedFillTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)tCnt;
    numRows = tiling->numRows;
    inner   = tiling->inner;
    maxChunk = tiling->maxChunk;
    if (maxChunk == 0) maxChunk = inner;

    rowStart = tId * tiling->perCoreRows;
    rowWork = (rowStart >= numRows) ? 0 :
              ((rowStart + tiling->perCoreRows > numRows) ? (numRows - rowStart)
                                                          : tiling->perCoreRows);

    xGm.SetGlobalBuffer((__gm__ uint8_t*)x);
    maskGm.SetGlobalBuffer((__gm__ uint8_t*)mask);
    valueGm.SetGlobalBuffer((__gm__ bfloat16_t*)value, 1);
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y);

    uint64_t rowBytes = ((static_cast<uint64_t>(maxChunk) * sizeof(bfloat16_t) + 31) / 32) * 32;
    if (rowBytes == 0) rowBytes = 32;
    pipe.InitBuffer(inQueueX, 2, static_cast<uint32_t>(rowBytes));
    pipe.InitBuffer(outQueueY, 2, static_cast<uint32_t>(rowBytes));
    pipe.InitBuffer(valueBuf, 32);   // 1 个 bfloat16，对齐到 32 字节
    pipe.InitBuffer(maskBuf, 32);    // 1 个 uint8，对齐到 32 字节

    padParams.isPad = false;
}

__aicore__ inline void KernelMaskedFill::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // 先读一次标量 value
    bfloat16_t vVal;
    {
        LocalTensor<bfloat16_t> vUb = valueBuf.Get<bfloat16_t>();
        DataCopyParams vp;
        vp.blockCount = 1;
        vp.blockLen = static_cast<uint16_t>(sizeof(bfloat16_t));
        vp.srcStride = 0;
        vp.dstStride = 0;
        DataCopyPad(vUb, valueGm, vp, padParams);
        PipeBarrier<PIPE_ALL>();
        vVal = vUb.GetValue(0);
    }

    for (uint32_t r = 0; r < rowWork; r++) {
        uint64_t gRow = static_cast<uint64_t>(rowStart + r);
        // 读 mask[gRow]
        uint8_t mVal;
        {
            LocalTensor<uint8_t> mUb = maskBuf.Get<uint8_t>();
            DataCopyParams mp;
            mp.blockCount = 1;
            mp.blockLen = static_cast<uint16_t>(sizeof(uint8_t));
            mp.srcStride = 0;
            mp.dstStride = 0;
            DataCopyPad(mUb, maskGm[gRow], mp, padParams);
            PipeBarrier<PIPE_ALL>();
            mVal = mUb.GetValue(0);
        }

        uint64_t rowBase = gRow * inner;
        uint64_t remain = inner;
        bool setMask = (mVal != 0);
        for (uint64_t col = 0; col < inner; col += maxChunk) {
            uint64_t chunk = (remain > maxChunk) ? maxChunk : remain;
            remain -= chunk;
            uint16_t chunkBytes = static_cast<uint16_t>(chunk * sizeof(bfloat16_t));
            DataCopyParams p;
            p.blockCount = 1;
            p.blockLen = chunkBytes;
            p.srcStride = 0;
            p.dstStride = 0;

            LocalTensor<bfloat16_t> xUb = inQueueX.AllocTensor<bfloat16_t>();
            // xGm 按字节寻址，xUb 也 reinterpret 成 uint8 才两侧同型（4 参 DataCopyPad
            // 要求类型一致）；元素计算仍走 xUb 的 bfloat16 视图。
            DataCopyPad(xUb.template ReinterpretCast<uint8_t>(),
                        xGm[(rowBase + col) * sizeof(bfloat16_t)], p, padParams);
            PipeBarrier<PIPE_ALL>();

            LocalTensor<bfloat16_t> yUb = outQueueY.AllocTensor<bfloat16_t>();
            for (uint32_t i = 0; i < chunk; i++) {
                bfloat16_t xv = xUb.GetValue(static_cast<int32_t>(i));
                yUb.SetValue(static_cast<int32_t>(i), setMask ? vVal : xv);
            }
            PipeBarrier<PIPE_ALL>();

            // yGm 按字节寻址，yUb 也 reinterpret 成 uint8 才两侧同型（3 参 DataCopyPad
            // 要求类型一致，见 tensor_move/fill）。
            DataCopyPad(yGm[(rowBase + col) * sizeof(bfloat16_t)],
                        yUb.template ReinterpretCast<uint8_t>(), p);
            inQueueX.FreeTensor(xUb);
            outQueueY.FreeTensor(yUb);
            PipeBarrier<PIPE_MTE3>();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // MASKED_FILL_H
