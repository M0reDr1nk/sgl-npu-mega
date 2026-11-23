/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ZerosLike Kernel - aclnnInplaceZero_ZerosLikeAiCore_ZerosLike
 * y[i] = 0   输入 INT32, 输出 INT32 (与 x 同 shape/dtype，不读取 x 数据)
 * 二维 [M, N]: 按行切分到多核，行内大 N 分块 (ZL_MAX_CHUNK)。
 */
#ifndef ZEROS_LIKE_H
#define ZEROS_LIKE_H

#include "kernel_operator.h"
#include "../op_host/zeros_like_tiling.h"

using namespace AscendC;
using namespace mk::operators;

constexpr uint32_t ZL_MAX_CHUNK = 2048;

class KernelZerosLike {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ ZerosLikeTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, 2> outQueueY;   // int32 (全零输出)

    GlobalTensor<int32_t> yGm;

    uint32_t numElement;
    uint32_t rows;
    uint32_t inner;
    uint32_t rowStart;   // 本核起始行 (全局行号)
    uint32_t rowWork;    // 本核处理的行数

    DataCopyPadParams padParams;
};

__aicore__ inline void KernelZerosLike::Init(
    GM_ADDR x, GM_ADDR y,
    const __gm__ ZerosLikeTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)x;
    (void)tCnt;
    numElement = tiling->numElement;
    rows = tiling->rows;
    inner = tiling->inner;

    yGm.SetGlobalBuffer((__gm__ int32_t*)y, numElement);

    uint32_t blockRows = tiling->blockRows;
    rowStart = tId * blockRows;
    rowWork = (rowStart >= rows) ? 0 :
              ((rowStart + blockRows > rows) ? (rows - rowStart) : blockRows);

    // 行内分块缓冲: 单块 = min(inner, ZL_MAX_CHUNK) 个 int32
    uint32_t chunkSize = (inner < ZL_MAX_CHUNK) ? inner : ZL_MAX_CHUNK;
    if (chunkSize == 0) chunkSize = 1;
    uint32_t yBytes = (chunkSize * sizeof(int32_t) + 31) / 32 * 32;
    if (yBytes == 0) yBytes = 32;
    pipe.InitBuffer(outQueueY, 2, yBytes);

    padParams.isPad = false;
}

__aicore__ inline void KernelZerosLike::Process()
{
    if (rowWork == 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // 逐行填零: 每行内按 ZL_MAX_CHUNK 分块
    for (uint32_t r = 0; r < rowWork; r++) {
        uint64_t rowBase = static_cast<uint64_t>(rowStart + r) * inner;
        uint32_t remain = inner;
        for (uint32_t offset = 0; offset < inner; offset += ZL_MAX_CHUNK) {
            uint32_t chunk = (remain > ZL_MAX_CHUNK) ? ZL_MAX_CHUNK : remain;
            remain -= chunk;

            // 分配输出 UB 并填零
            LocalTensor<int32_t> yUb = outQueueY.AllocTensor<int32_t>();
            for (uint32_t i = 0; i < chunk; i++) {
                yUb.SetValue(i, 0);
            }
            PipeBarrier<PIPE_ALL>();

            // 拷出 y (全零)
            DataCopyParams yp;
            yp.blockCount = 1;
            yp.blockLen = static_cast<uint16_t>(chunk * sizeof(int32_t));
            yp.srcStride = 0;
            yp.dstStride = 0;
            DataCopyPad(yGm[rowBase + offset], yUb, yp);
            PipeBarrier<PIPE_MTE3>();
            outQueueY.FreeTensor(yUb);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

#endif // ZEROS_LIKE_H
