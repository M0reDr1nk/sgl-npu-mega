/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Equal Kernel - aclnnGeScalar (== 分支)
 * out[i] = (x[i] == scalar) ? 1 : 0   输入 INT32, 输出 BOOL(uint8)
 * scalar 来自 tiling 的 scalarValue（attribute），不读 [1] tensor。
 */
#ifndef EQUAL_H
#define EQUAL_H

#include "kernel_operator.h"
#include "../op_host/equal_tiling.h"

using namespace AscendC;
using namespace mk::operators;

constexpr uint32_t EQ_MAX_CHUNK = 2048;

class KernelEqual {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ EqualTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;     // int32
    TQue<QuePosition::VECOUT, 2> outQueueY;   // uint8 (BOOL)

    GlobalTensor<int32_t> xGm;
    GlobalTensor<uint8_t> yGm;

    int32_t sVal;        // 第二个入参：标量数值（tiling.scalarValue 为 uint32，位模式一致，负值走 2 补码）
    uint32_t numElement;
    uint32_t blockSize;
    uint32_t rowStart;
    uint32_t rowWork;

    DataCopyPadParams padParams;
};

__aicore__ inline void KernelEqual::Init(
    GM_ADDR x, GM_ADDR y,
    const __gm__ EqualTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)tCnt;
    numElement = tiling->numElement;
    blockSize  = tiling->blockSize;
    sVal       = tiling->scalarValue;

    xGm.SetGlobalBuffer((__gm__ int32_t*)x, numElement);
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y, numElement);

    rowStart = tId * blockSize;
    rowWork = (rowStart >= numElement) ? 0 :
              ((rowStart + blockSize > numElement) ? (numElement - rowStart) : blockSize);

    uint32_t chunkSize = (blockSize < EQ_MAX_CHUNK) ? blockSize : EQ_MAX_CHUNK;
    uint32_t xBytes  = (chunkSize * sizeof(int32_t) + 31) / 32 * 32;
    uint32_t yBytes  = (chunkSize * sizeof(uint8_t) + 31) / 32 * 32;
    if (xBytes == 0) xBytes = 32;
    if (yBytes == 0) yBytes = 32;
    pipe.InitBuffer(inQueueX, 2, xBytes);
    pipe.InitBuffer(outQueueY, 2, yBytes);

    padParams.isPad = false;
}

__aicore__ inline void KernelEqual::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    uint32_t remain = rowWork;
    for (uint32_t offset = 0; offset < rowWork; offset += EQ_MAX_CHUNK) {
        uint32_t chunk = (remain > EQ_MAX_CHUNK) ? EQ_MAX_CHUNK : remain;
        remain -= chunk;

        // 拷入 x (MTE2)。用 PipeBarrier 代替 TQue 的 EnQue/DeQue 隐式 V 同步，
        // 保证后续 GetValue 读到的是已落地的数据 (与 add/index 的约定一致)。
        LocalTensor<int32_t> xUb = inQueueX.AllocTensor<int32_t>();
        DataCopyParams xp;
        xp.blockCount = 1;
        xp.blockLen = static_cast<uint16_t>(chunk * sizeof(int32_t));
        xp.srcStride = 0;
        xp.dstStride = 0;
        DataCopyPad(xUb, xGm[rowStart + offset], xp, padParams);
        PipeBarrier<PIPE_ALL>();

        // 计算 out[i] = (x[i] == scalar) ? 1 : 0
        LocalTensor<uint8_t> yUb = outQueueY.AllocTensor<uint8_t>();
        for (uint32_t i = 0; i < chunk; i++) {
            int32_t xVal = xUb.GetValue(i);
            yUb.SetValue(i, (xVal == sVal) ? 1 : 0);
        }
        // 等 SetValue (V pipe) 全部完成后，再让 MTE3 读取 yUb 拷出
        PipeBarrier<PIPE_ALL>();

        // 拷出 y (MTE3)
        DataCopyParams yp;
        yp.blockCount = 1;
        yp.blockLen = static_cast<uint16_t>(chunk * sizeof(uint8_t));
        yp.srcStride = 0;
        yp.dstStride = 0;
        DataCopyPad(yGm[rowStart + offset], yUb, yp);
        inQueueX.FreeTensor(xUb);
        outQueueY.FreeTensor(yUb);
        PipeBarrier<PIPE_MTE3>();
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // EQUAL_H
