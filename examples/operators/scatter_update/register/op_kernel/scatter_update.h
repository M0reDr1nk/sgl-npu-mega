#ifndef SCATTER_UPDATE_H
#define SCATTER_UPDATE_H

#include "kernel_operator.h"
#include "../op_host/scatter_update_tiling.h"

using namespace AscendC;
using namespace mk::operators;

// 纯 DMA 散写: data[indices[i], :] = updates[i, :]
//  - T:     data/updates 元素类型 (按 dtypeKey 实例化)
//  - IDX_T: indices 元素类型 (int32_t / int64_t, 按 indicesDtypeSize 实例化)
//
// 搬运策略 (对比旧版逐行 GM->UB->GM + 2 次 PipeBarrier/行):
//  1. indices 按窗口批量拷入 (窗口 ≤ kIdxWindowRows 行, 单次拷贝 ≤ 65535B),
//     每窗口一次 PIPE_ALL (标量 GetValue 读 UB 前必须排空, 见 index.h 同款约定);
//  2. updates 为 GM 连续段: 每批 multipleRows 行整块读入, 1 次 MTE2;
//  3. 行散写只下发不等待 (目的行互不重叠), 每批末尾统一事件同步。
//  跨流水线 MTE2->MTE3 / MTE3->MTE2 必须用 SetFlag/WaitFlag<HardEvent>,
//  不能用 PipeBarrier<PIPE_MTE2> (只约束 MTE2 自身, 会写出 UB 残留垃圾)。
//  同步次数由 2*K 次全量 barrier 降为每批 2 次事件 (每窗口另 1 次 PIPE_ALL)。
//  越界/负索引 (如 SGLang slot_mapping 的 -1 填充) 跳过, 防止野写。
template <typename T, typename IDX_T>
class KernelScatterUpdate {
public:
    __aicore__ inline void Init(
        GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
        const __gm__ ScatterUpdateTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    static constexpr uint32_t kIdxWindowBytes = 16 * 1024;  // indices 窗口缓冲上限

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;   // updates 批量搬运缓冲
    TBuf<QuePosition::VECIN> indexBuf;      // indices 窗口缓冲

    GlobalTensor<T> dataGm, updatesGm;
    GlobalTensor<IDX_T> indicesGm;

    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t updateRows;
    uint32_t indicesDim;
    uint32_t updateBlockRows;
    uint32_t numCores;
    uint32_t isFp8;
    uint32_t updateStart;
    uint32_t updateWork;
    uint32_t rowBytes;
    uint32_t multipleRows;      // 单批行数 (受 65535B blockLen 与缓冲约束)
    uint32_t idxWindowRows;     // 单窗口 indices 行数
    uint32_t idxChunkElems;     // indices 单次 DataCopyPad 元素数 (uint16 blockLen 约束)
    DataCopyPadParams padParams;
};

template <typename T, typename IDX_T>
__aicore__ inline void KernelScatterUpdate<T, IDX_T>::Init(
    GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
    const __gm__ ScatterUpdateTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    (void)y;      // 原地更新: 输出与 data 同地址, 写路径统一走 dataGm
    (void)tCnt;

    totalRows       = tiling->totalRows;
    rowSize         = tiling->rowSize;
    updateRows      = tiling->updateRows;
    indicesDim      = tiling->indicesDim;
    updateBlockRows = tiling->updateBlockRows;
    numCores        = tiling->numCores;
    isFp8           = tiling->isFp8;

    // size 参数按 uint64 计算: 大 cache 的 totalRows*rowSize 可能超过 2^32
    dataGm.SetGlobalBuffer((__gm__ T*)data,
        static_cast<uint64_t>(totalRows) * rowSize);
    indicesGm.SetGlobalBuffer((__gm__ IDX_T*)indices,
        static_cast<uint64_t>(updateRows) * indicesDim);
    updatesGm.SetGlobalBuffer((__gm__ T*)updates,
        static_cast<uint64_t>(updateRows) * rowSize);

    updateStart = tId * updateBlockRows;
    if (updateStart >= updateRows) {
        updateWork = 0;
    } else {
        updateWork = (updateStart + updateBlockRows > updateRows)
            ? (updateRows - updateStart)
            : updateBlockRows;
    }

    // updates 批量搬运: 单批 ≤ multipleRows 行 (batchBytes ≤ 65535B blockLen 上限)
    rowBytes = rowSize * sizeof(T);
    multipleRows = 32;
    uint32_t maxChunkBytes = rowBytes * multipleRows;
    if (maxChunkBytes > 65535) multipleRows = 65535 / rowBytes;
    if (multipleRows < 1) multipleRows = 1;
    // UB 源地址必须 32B 对齐: 行字节非 32B 整数倍时(如 [K,1] fp32 的 4B 行),
    // 批内第 r 行落在 r*rowBytes 上不对齐, 退化为逐行处理(偏移恒为 0)。
    if (rowBytes % 32 != 0) multipleRows = 1;

    // UB 缓冲按 32B 粒度分配 (窄行如 [K,1] fp32 只有 4B, 不足一个 block)
    uint32_t batchBufBytes = rowBytes * multipleRows;
    if (batchBufBytes < 32) batchBufBytes = 32;
    pipe.InitBuffer(inQueueX, 2, batchBufBytes);

    // indices 窗口: 窗口行数受缓冲 (kIdxWindowBytes) 与单拷贝 blockLen (uint16)
    // 双重约束; K 超过窗口时按窗口分批重载。
    uint32_t idxRowBytes = indicesDim * sizeof(IDX_T);
    idxWindowRows = kIdxWindowBytes / idxRowBytes;
    if (idxWindowRows < 1) idxWindowRows = 1;      // indicesDim 很大时逐行加载
    // 分块偏移必须落在 32B 边界, 否则 DataCopyPad 的 UB 目的地址不对齐
    uint32_t idxElemsPerBlock = 32 / sizeof(IDX_T);
    idxChunkElems = 65535 / sizeof(IDX_T);
    idxChunkElems = idxChunkElems / idxElemsPerBlock * idxElemsPerBlock;
    if (idxChunkElems < idxElemsPerBlock) idxChunkElems = idxElemsPerBlock;
    uint32_t windowBytes = idxWindowRows * idxRowBytes;
    if (windowBytes == 0) windowBytes = 1;
    uint32_t alignedWindowBytes = (windowBytes + 31) / 32 * 32;
    pipe.InitBuffer(indexBuf, alignedWindowBytes);

    padParams.isPad = false;
}

template <typename T, typename IDX_T>
__aicore__ inline void KernelScatterUpdate<T, IDX_T>::Process()
{
    if (updateWork == 0) {
        return;
    }

    // ── 窗口循环: 每窗口批量拷入 indices, PIPE_ALL 后标量读取 ──────────────
    for (uint32_t wBase = 0; wBase < updateWork; wBase += idxWindowRows) {
        uint32_t wRows = (updateWork - wBase < idxWindowRows)
            ? (updateWork - wBase) : idxWindowRows;

        LocalTensor<IDX_T> idxLocal = indexBuf.Get<IDX_T>();
        for (uint32_t c = 0; c < wRows * indicesDim; c += idxChunkElems) {
            uint32_t elems = (wRows * indicesDim - c < idxChunkElems)
                ? (wRows * indicesDim - c) : idxChunkElems;
            DataCopyParams idxParams;
            idxParams.blockCount = 1;
            idxParams.blockLen = static_cast<uint16_t>(elems * sizeof(IDX_T));
            idxParams.srcStride = 0;
            idxParams.dstStride = 0;
            DataCopyPad(idxLocal[c],
                        indicesGm[static_cast<uint64_t>(updateStart + wBase) * indicesDim + c],
                        idxParams, padParams);
        }
        PipeBarrier<PIPE_ALL>();

        // ── 批循环: updates 整块读入, 行散写流水下发 ──────────────────────
        for (uint32_t b = 0; b < wRows; b += multipleRows) {
            uint32_t rows = (wRows - b < multipleRows) ? (wRows - b) : multipleRows;

            LocalTensor<T> buf = inQueueX.AllocTensor<T>();

            // updates 本批 rows 行在 GM 连续: 1 次 MTE2 整块读入
            DataCopyParams inParams;
            inParams.blockCount = 1;
            inParams.blockLen = static_cast<uint16_t>(rows * rowBytes);
            inParams.srcStride = 0;
            inParams.dstStride = 0;
            DataCopyPad(buf, updatesGm[static_cast<uint64_t>(updateStart + wBase + b) * rowSize],
                        inParams, padParams);
            // MTE2 -> MTE3 是跨流水线 RAW。PipeBarrier<PIPE_MTE2>() 只约束 MTE2 自身,
            // 不保证 MTE3 读到搬入 UB 的结果(实测会写出 UB 残留垃圾, 误差可达 FP8 量程),
            // 必须用显式事件同步(MK 仓库内 reshape_and_cache_nd 同款写法)。
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            // 行散写: 只下发不逐行等待, 各行目的行互不重叠
            DataCopyParams outParams;
            outParams.blockCount = 1;
            outParams.blockLen = static_cast<uint16_t>(rowBytes);
            outParams.srcStride = 0;
            outParams.dstStride = 0;
            for (uint32_t r = 0; r < rows; r++) {
                int64_t dstRow = static_cast<int64_t>(
                    idxLocal.GetValue(static_cast<int32_t>((b + r) * indicesDim)));
                if (dstRow < 0 || dstRow >= static_cast<int64_t>(totalRows)) {
                    continue;           // 越界/填充槽(-1)跳过
                }
                // uint64 地址运算: totalRows*rowSize 可能超过 2^32
                DataCopyPad(dataGm[static_cast<uint64_t>(dstRow) * rowSize],
                            buf[r * rowSize], outParams);
            }
            // MTE3 -> MTE2: 下一批会复用本 buffer, 等散写读完 UB 再释放
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            inQueueX.FreeTensor(buf);
        }
    }
    PipeBarrier<PIPE_ALL>();           // 兜底排空 (非 megakernel 直调路径)
}


#endif // SCATTER_UPDATE_H
