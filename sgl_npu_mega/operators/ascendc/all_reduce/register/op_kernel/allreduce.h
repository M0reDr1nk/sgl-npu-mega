#ifdef ENABLE_PLATFORM_A3
//
// Created by x00464572 on 2025/11/21.
//

#ifndef MEGAKERNEL_ALLREDUCE_H
#define MEGAKERNEL_ALLREDUCE_H
#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allreduce_tiling.h"
using namespace AscendC;
constexpr size_t MB_SIZE = 1024 * 1024;
constexpr size_t FLAG_TAIL_OFFSET = MB_SIZE;
constexpr size_t FLAG_STRIDE = 16;      // 16个int组成一个64bit的cache
constexpr size_t A3_UB_SIZE = 90 * 1024;
// shmemPtr 为独立 workspace (ShmemRecyclable)，inData/outData 在普通 GM 上
template<typename T>
inline __aicore__ void CopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    uint32_t ubSize = A3_UB_SIZE ;
#ifdef ENABLE_PLATFORM_A5
    ubSize = AscendC::GetUBSizeInBytes();
#endif
    if (ubMoveNum > ubSize / sizeof(T) / 2 ) {
        ubMoveNum = (ubSize / sizeof(T) / 2 ); 
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);


    constexpr int32_t BufferNum = 2;
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = ubSize / BufferNum; // half of UB size
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    // [ReduceScatter] 2. Pre Interface Sync
    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;  // 元素个数偏移

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        // [ReduceScatter] 2. Pre Interface Sync
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        // [ReduceScatter] 3. Start shmem_mte_get_mem_nbi
        AscendC::DataCopyExtParams dataCopyParams(
            1,
            curProcessNum * sizeof(T),
            0,
            0,
            0
        );
        AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(buf, src[inputOffset], dataCopyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::DataCopyPad(dst[outputOffset], buf, dataCopyParams);

        // [ReduceScatter] 4. Post Interface Sync
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }
    // [ReduceScatter] 4. Post Interface Sync

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}
template<typename T>
inline __aicore__ void all_reduce_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    size_t flag_offset = 99 * MB_SIZE;

    // 前 rankSize 个是 remote flags，后 rankSize 个是 local flags；
    // 再预留两个 generation flags 用于 input-ready 和 reduce-base-ready。
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;
    __gm__ int32_t* set_flag_ptr = nullptr;
    __gm__ int32_t* wait_flag_ptr = nullptr;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    dcci((__gm__ int32_t *)local_flag_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT);
    // Phase 0: tile 0 把 inData(GM) 拷贝到 shmemPtr(shmem workspace)
    // 之后所有跨卡读取用 shmem_ptr(shmemPtr, i) 而非 shmem_ptr(inData, i)
    {
        // Use the per-invocation generation instead of a permanent value of
        // 1.  The workspace is reused by every all-reduce in the model; a
        // constant ready flag lets later invocations consume stale input.
        __gm__ int32_t* ready_flag = flag_ptr + 2 * rankSize * FLAG_STRIDE;
        if (i == 0) {
            AscendC::GlobalTensor<T> gm_src;
            gm_src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inData));
            AscendC::GlobalTensor<T> shmem_dst;
            shmem_dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(shmemPtr));
            CopyGMToGM<T>(shmem_dst, gm_src, len, len);
            AscendC::PipeBarrier<PIPE_ALL>();
            shmemx_signal_op(
                ready_flag, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
        } else {
            shmem_signal_wait_until(
                ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
        }
    }

    GM_ADDR interData = shmemPtr + len * sizeof(T);
    __gm__ T* src_ptr = reinterpret_cast<__gm__ T*>(shmem_ptr(shmemPtr, i));
    __gm__ T* dst_ptr = reinterpret_cast<__gm__ T*>(interData);
    AscendC::GlobalTensor<T> src;
    src.SetGlobalBuffer(src_ptr + rank * len / rankSize);
    AscendC::GlobalTensor<T> dst;
    dst.SetGlobalBuffer(dst_ptr);
    // The rank tile initializes interData with this rank's own contribution.
    // Other tiles must not issue atomic adds until that ordinary copy is
    // complete.  Keep this readiness state separate from local_flag_ptr,
    // which was already advanced at function entry and therefore cannot be
    // used as a completion signal for the copy.
    __gm__ int32_t* reduce_ready_flag =
        flag_ptr + (2 * rankSize + 1) * FLAG_STRIDE;
    if (i == rank) {
        CopyGMToGM(dst, src, len / rankSize, len / rankSize);
        shmemx_signal_op(
            reduce_ready_flag, local_flag_value,
            ACLSHMEM_SIGNAL_SET, rank);
    } else {        // 其他core：先等第rank个core完成普通写，再通知其他卡，等待其他卡的信号，再从其他卡搬运data
        // 等待 tile i==rank 完成本卡数据的普通写，避免 atomic add 被普通写覆盖
        // shmem_signal_wait_until(
        //    reduce_ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
        shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
        // set第i卡的第rank个flag，
        set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
        wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
        shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
        // wait 本卡的第i个remote flag
        shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

        // 从第i个卡搬运data
        AscendC::SetAtomicAdd<T>();
        AscendC::PipeBarrier<PIPE_ALL>();

        CopyGMToGM(dst, src, len / rankSize, len / rankSize);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicNone();
    }

    // 完成RS，本卡卡内同步保证结果完整
    flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    local_flag_ptr = flag_ptr + (i + rankSize) * FLAG_STRIDE;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;
    dcci((__gm__ int32_t *)local_flag_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT);
    shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);
    for (int local_flag_id = 0; local_flag_id < rankSize; local_flag_id++) {
        if (local_flag_id == i) {
            continue;
        }
        __gm__ int32_t* ith_local_flag_ptr = flag_ptr + (local_flag_id + rankSize) * FLAG_STRIDE;
        shmem_signal_wait_until(ith_local_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);
    }
    // 远端同步
    // set第i卡的第rank个flag，
    set_flag_ptr = flag_ptr + rank * FLAG_STRIDE;
    wait_flag_ptr = flag_ptr + i * FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
    // wait 本卡的第i个remote flag
    shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

    // 从第i个卡搬运data
    src_ptr = reinterpret_cast<__gm__ T*>(shmem_ptr(interData, i));
    dst_ptr = reinterpret_cast<__gm__ T*>(outData) + i * len / rankSize;
    src.SetGlobalBuffer(src_ptr);
    dst.SetGlobalBuffer(dst_ptr);
    CopyGMToGM(dst, src, len / rankSize, len / rankSize);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif //MEGAKERNEL_ALLREDUCE_H

#else
//
// One-shot allreduce kernel (in-place replacement of the original ring allreduce).
//

#ifndef MEGAKERNEL_ALLREDUCE_H
#define MEGAKERNEL_ALLREDUCE_H

#include "kernel_operator.h"
#include "shmem.h"
#include "../../../common/mk_collective_sync_layout.h"
#include "../../../common/mk_collective_peer_flag.h"

using namespace AscendC;

constexpr uint32_t ONE_SHOT_FLAG_STRIDE = mk_collective::kFlagStride;
constexpr uint32_t ONE_SHOT_A3_UB_SIZE = 90 * 1024;
constexpr uint32_t ONE_SHOT_UB_ALIGN_BYTES = 32;

inline __aicore__ uint32_t GetOneShotUbSize()
{
    uint32_t ubSize = ONE_SHOT_A3_UB_SIZE;
#ifdef ENABLE_PLATFORM_A5
    ubSize = AscendC::GetUBSizeInBytes();
#endif
    return ubSize;
}

template<typename T>
inline __aicore__ void CopyOneShotGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    uint32_t ubSize = GetOneShotUbSize();

    if (ubMoveNum > ubSize / sizeof(T) / 2 ) {
        ubMoveNum = (ubSize / sizeof(T) / 2 ); 
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    constexpr int32_t BufferNum = 2;
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = ubSize / BufferNum; // half of UB size
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    // [ReduceScatter] 2. Pre Interface Sync
    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;  // 元素个数偏移

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        // [ReduceScatter] 2. Pre Interface Sync
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        // [ReduceScatter] 3. Start shmem_mte_get_mem_nbi
        AscendC::DataCopyExtParams dataCopyParams(
            1,
            curProcessNum * sizeof(T),
            0,
            0,
            0
        );
        AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(buf, src[inputOffset], dataCopyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::DataCopyPad(dst[outputOffset], buf, dataCopyParams);

        // [ReduceScatter] 4. Post Interface Sync
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }
    // [ReduceScatter] 4. Post Interface Sync

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

inline __aicore__ void GetOneShotChunkInfo(
    uint32_t totalRows,
    uint32_t rowSize,
    uint32_t rankSize,
    uint32_t chunkId,
    uint32_t &chunkElementOffset,
    uint32_t &chunkElements)
{
    // uint32_t baseRows = totalRows / rankSize;
    // uint32_t extraRows = totalRows % rankSize;
    // uint32_t chunkRows = baseRows + (chunkId < extraRows ? 1 : 0);
    // uint32_t rowOffset = chunkId * baseRows + (chunkId < extraRows ? chunkId : extraRows);
    // chunkElementOffset = rowOffset * rowSize;
    // chunkElements = chunkRows * rowSize;
    uint32_t totalElements = totalRows * rowSize;
    chunkElements = totalElements / rankSize;
    chunkElementOffset = chunkId * chunkElements;
}

// Ready/done waits use CMP_GE: Sessions multiplex ShmemPersistent from offset 0
// (MTP vs target), so a slot can already be past this generation. EQ hangs.
inline __aicore__ int readyCmp()
{
    return ACLSHMEM_CMP_GE;
}

inline __aicore__ void waitChunkDoneGe(
    __gm__ int32_t *stageReadyFlags,
    uint32_t chunkId,
    uint32_t consumer,
    uint32_t myRank,
    uint32_t rankSize,
    int32_t previousGeneration)
{
    __gm__ int32_t *doneLocal =
        stageReadyFlags + mk_collective::doneSlot(chunkId, consumer, rankSize) * ONE_SHOT_FLAG_STRIDE;
    mk_collective::waitPeerFlagGe(doneLocal, consumer, myRank, previousGeneration);
}

inline __aicore__ void waitChunkReadyGe(
    __gm__ int32_t *stageReadyFlags,
    uint32_t chunkId,
    uint32_t sourceRank,
    uint32_t myRank,
    uint32_t rankSize,
    int32_t generation)
{
    __gm__ int32_t *readyLocal =
        stageReadyFlags + mk_collective::readySlot(chunkId, sourceRank, rankSize) * ONE_SHOT_FLAG_STRIDE;
    mk_collective::waitPeerFlagGe(readyLocal, sourceRank, myRank, generation);
}

inline __aicore__ void publishChunkReady(
    __gm__ int32_t *stageReadyFlags,
    uint32_t chunkId,
    uint32_t myRank,
    uint32_t rankSize,
    int32_t generation)
{
    __gm__ int32_t *myChunkReady =
        stageReadyFlags + mk_collective::readySlot(chunkId, myRank, rankSize) * ONE_SHOT_FLAG_STRIDE;
    mk_collective::publishLocalFlag(myChunkReady, generation, myRank);
}

template <typename T>
inline __aicore__ void ReduceBlockPrologue(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId)
{
    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // rank 0 是所有 PE 共同的累加起点。等的是对端 chunk 自己发出的 ready，
    // 不是本卡另一个 tile（peer-flag：读 source PE 上的字）。
    waitChunkReadyGe(stageReadyFlags, chunkId, /*sourceRank=*/0, rank, rankSize, generation);

    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    __gm__ T *rankZeroStage =
        reinterpret_cast<__gm__ T *>(shmem_ptr(stageShmem, 0));
    AscendC::GlobalTensor<T> rankZeroInput;
    rankZeroInput.SetGlobalBuffer(rankZeroStage);
    AscendC::DataCopyPad(
        sumBuffer, rankZeroInput[blockElementOffset], copyParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(0));
}

template <typename T>
inline __aicore__ void ReduceBlockMainloop(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t ubSlotElements,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId)
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // rank 0 已由 Prologue 发射。其余 rank 按 ready 时机尽早搬入独立 UB
    // 槽位；reduceRank 只按全局 rank 递增，保证 BF16 累加顺序一致。
    uint32_t allRanksMask = (1u << rankSize) - 1u;
    uint32_t issuedRanksMask = 1u;
    for (uint32_t reduceRank = 0; reduceRank < rankSize; ++reduceRank) {
        uint32_t reduceRankMask = 1u << reduceRank;
        do {
            // 等待当前 reduceRank 可发射时，顺便发射其他已经 ready 的 rank。
            // 全部 DMA 发射后不再访问 ready flag，只按 rank 顺序等待和累加。
            if (issuedRanksMask != allRanksMask) {
                for (uint32_t sourceRank = 1; sourceRank < rankSize; ++sourceRank) {
                    uint32_t sourceRankMask = 1u << sourceRank;
                    if ((issuedRanksMask & sourceRankMask) != 0) {
                        continue;
                    }

                    __gm__ int32_t *sourceFlag =
                        stageReadyFlags + mk_collective::readySlot(chunkId, sourceRank, rankSize) * ONE_SHOT_FLAG_STRIDE;
                    if (!mk_collective::testPeerFlag(
                            sourceFlag, sourceRank, rank, readyCmp(), generation)) {
                        continue;
                    }

                    AscendC::LocalTensor<T> sourceSlot;
                    sourceSlot.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
                    sourceSlot.address_.bufferAddr =
                        static_cast<uint64_t>(sourceRank) * ubSlotElements * sizeof(T);

                    __gm__ T *remoteStage =
                        reinterpret_cast<__gm__ T *>(shmem_ptr(stageShmem, sourceRank));
                    AscendC::GlobalTensor<T> remote;
                    remote.SetGlobalBuffer(remoteStage);
                    AscendC::DataCopyPad(
                        sourceSlot, remote[blockElementOffset], copyParams, padParams);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(
                        static_cast<AscendC::TEventID>(sourceRank));
                    issuedRanksMask |= sourceRankMask;
                }
            }
        } while ((issuedRanksMask & reduceRankMask) == 0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(
            static_cast<AscendC::TEventID>(reduceRank));
        if (reduceRank != 0) {
            AscendC::LocalTensor<T> sourceSlot;
            sourceSlot.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
            sourceSlot.address_.bufferAddr =
                static_cast<uint64_t>(reduceRank) * ubSlotElements * sizeof(T);
            AscendC::Add(sumBuffer, sumBuffer, sourceSlot, blockElements);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

template <typename T>
inline __aicore__ void ReduceBlockEpilogue(
    GM_ADDR outData,
    uint32_t blockElementOffset,
    uint32_t blockElements
    )
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::GlobalTensor<T> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(outData));

    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));

    AscendC::DataCopyPad(output[blockElementOffset], sumBuffer, copyParams);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

// Publish and consume are separate tile waves.  A static AIV queue can run
// several chunks of this op back to back, and TP ranks do not share one queue
// order.  Publish only writes this chunk and signals; it must not wait for
// another chunk.  Consume waits for remote publish signals, never for a
// sibling consume tile.  The tile graph barrier guarantees every local
// publish tile has finished before any local consume tile starts.
template <typename T>
inline __aicore__ void allreduce_publish_stage(
    GM_ADDR inData,
    GM_ADDR stageShmem,
    GM_ADDR syncShmem,
    uint32_t totalElements,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId)
{
    uint32_t totalRows = totalElements / rowSize;
    uint32_t chunkElementOffset = 0;
    uint32_t chunkElements = 0;
    GetOneShotChunkInfo(
        totalRows, rowSize, rankSize, chunkId, chunkElementOffset, chunkElements);

    // 每个 chunk 一份 epoch，和其它 chunk 无关。读之前先把本核 cacheline 丢掉，
    // 避免拿到上一轮写者留在别的核上的旧值。
    __gm__ int32_t *stageReadyFlags = reinterpret_cast<__gm__ int32_t *>(syncShmem);
    const uint32_t epochSlot = mk_collective::epochSlot(chunkId, rankSize);
    __gm__ int32_t *localEpoch =
        stageReadyFlags + epochSlot * ONE_SHOT_FLAG_STRIDE;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    int32_t generation = *localEpoch + 1;
    const int32_t previousGeneration = generation - 1;
    // Before reusing this chunk's stage, ensure every consumer finished the
    // previous generation.  This wait belongs to the next invocation, not the
    // end of the current one, so it cannot couple this chunk to a sibling that
    // is still queued behind it in the peer's AIV FIFO.
    if (previousGeneration > 0) {
        for (uint32_t consumer = 0; consumer < rankSize; ++consumer) {
            // GE: Sessions multiplex one shmem heap and can leave done already
            // past previousGeneration; EQ would hang publish forever.
            waitChunkDoneGe(
                stageReadyFlags, chunkId, consumer, rank, rankSize, previousGeneration);
        }
    }

    // 本 chunk 只写自己那一段，和本卡其它 chunk 的地址不重叠，所以不用等 tile 0。
    // 拷完后在本 PE 落下 ready；consume 用 shmem_ptr 来读。
    if (chunkElements > 0) {
        AscendC::GlobalTensor<T> src;
        AscendC::GlobalTensor<T> dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(inData) + chunkElementOffset);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(stageShmem) + chunkElementOffset);
        CopyOneShotGMToGM(dst, src, static_cast<int32_t>(chunkElements),
            static_cast<int32_t>(chunkElements));
        shmem_quiet();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    publishChunkReady(stageReadyFlags, chunkId, rank, rankSize, generation);
}

template <typename T>
inline __aicore__ void allreduce_consume_stage(
    GM_ADDR outData,
    GM_ADDR stageShmem,
    GM_ADDR syncShmem,
    uint32_t totalElements,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId)
{
    uint32_t totalRows = totalElements / rowSize;
    uint32_t chunkElementOffset = 0;
    uint32_t chunkElements = 0;
    GetOneShotChunkInfo(
        totalRows, rowSize, rankSize, chunkId, chunkElementOffset, chunkElements);

    __gm__ int32_t *stageReadyFlags = reinterpret_cast<__gm__ int32_t *>(syncShmem);
    const uint32_t epochSlot = mk_collective::epochSlot(chunkId, rankSize);
    __gm__ int32_t *localEpoch =
        stageReadyFlags + epochSlot * ONE_SHOT_FLAG_STRIDE;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    // Publish did not advance epoch.  Both waves of this invocation share it.
    int32_t generation = *localEpoch + 1;

    uint32_t ubSize = GetOneShotUbSize();
    uint32_t ubSlotBytes = ubSize / rankSize;
    ubSlotBytes = ubSlotBytes / ONE_SHOT_UB_ALIGN_BYTES * ONE_SHOT_UB_ALIGN_BYTES;  // 32B 对齐
    uint32_t ubSlotElements = ubSlotBytes / sizeof(T);  // 每个 rank 的 UB 槽位容量
    uint32_t blockCount = chunkElements == 0 ? 0 : AscendC::DivCeil(chunkElements, ubSlotElements);

    // An empty chunk still has to observe every peer's publish.  Skipping the
    // reduce loop must not signal done ahead of a remote publish tile.
    if (blockCount == 0) {
        for (uint32_t sourceRank = 0; sourceRank < rankSize; ++sourceRank) {
            waitChunkReadyGe(
                stageReadyFlags, chunkId, sourceRank, rank, rankSize, generation);
        }
    }

    for (uint32_t blockId = 0; blockId < blockCount; ++blockId) {
        uint32_t blockOffsetInChunk = blockId * ubSlotElements;
        uint32_t blockElements =
            (blockOffsetInChunk + ubSlotElements < chunkElements)
            ? ubSlotElements
            : chunkElements - blockOffsetInChunk;
        uint32_t blockElementOffset = chunkElementOffset + blockOffsetInChunk;

        ReduceBlockPrologue<T>(
            stageShmem,
            stageReadyFlags,
            generation,
            blockElementOffset,
            blockElements,
            rank,
            rankSize,
            chunkId);

        ReduceBlockMainloop<T>(
            stageShmem,
            stageReadyFlags,
            generation,
            blockElementOffset,
            blockElements,
            ubSlotElements,
            rank,
            rankSize,
            chunkId);

        ReduceBlockEpilogue<T>(
            outData,
            blockElementOffset,
            blockElements);

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // 消费完成后报告 done。不要在本轮等待 done：等待发生在下一次 invocation
    // 写 stage 之前（publish 用 waitChunkDoneGe 读本 PE 的 done）。
    __gm__ int32_t *myChunkDone =
        stageReadyFlags + mk_collective::doneSlot(chunkId, rank, rankSize) * ONE_SHOT_FLAG_STRIDE;
    mk_collective::publishLocalFlag(myChunkDone, generation, rank);
    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

template <typename T>
inline __aicore__ void allreduce_one(
    GM_ADDR inData,
    GM_ADDR outData,
    GM_ADDR stageShmem,
    GM_ADDR syncShmem,
    uint32_t totalElements,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t chunkId,
    bool useDoubleBank,
    uint32_t columns)
{
    uint32_t chunkElementOffset = 0;
    uint32_t chunkElements = 0;
    if (columns == 2) {
        chunkElements = rowSize / columns;
        chunkElementOffset = chunkId * chunkElements;
    } else {
        GetOneShotChunkInfo(totalElements / rowSize, rowSize, rankSize, chunkId,
                            chunkElementOffset, chunkElements);
    }

    __gm__ int32_t *stageReadyFlags = reinterpret_cast<__gm__ int32_t *>(syncShmem);
    __gm__ int32_t *localEpoch =
        stageReadyFlags + mk_collective::epochSlot(chunkId, rankSize) * ONE_SHOT_FLAG_STRIDE;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    const int32_t generation = *localEpoch + 1;
    GM_ADDR stageBank = stageShmem;
    if (useDoubleBank) {
        // Ready(g+1) proves a peer has consumed g, so g+2 can reuse its bank.
        stageBank += static_cast<size_t>(generation & 1) * totalElements * sizeof(T);
    } else if (generation > 1) {
        for (uint32_t consumer = 0; consumer < rankSize; ++consumer) {
            waitChunkDoneGe(stageReadyFlags, chunkId, consumer, rank, rankSize, generation - 1);
        }
    }

    uint32_t ubSize = GetOneShotUbSize();
    uint32_t ubSlotBytes = ubSize / rankSize;
    ubSlotBytes = ubSlotBytes / ONE_SHOT_UB_ALIGN_BYTES * ONE_SHOT_UB_ALIGN_BYTES;
    uint32_t ubSlotElements = ubSlotBytes / sizeof(T);
    uint32_t blockCount = chunkElements == 0 ? 0 : AscendC::DivCeil(chunkElements, ubSlotElements);

    // Each tile publishes its own slice before waiting, so no tile waits for a
    // sibling that might still be queued behind it on the same AIV.
    if (chunkElements > 0) {
        AscendC::GlobalTensor<T> src;
        AscendC::GlobalTensor<T> dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(inData) + chunkElementOffset);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(stageBank) + chunkElementOffset);
        CopyOneShotGMToGM(dst, src, static_cast<int32_t>(chunkElements),
            static_cast<int32_t>(chunkElements));
        shmem_quiet();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    publishChunkReady(stageReadyFlags, chunkId, rank, rankSize, generation);

    if (blockCount == 0) {
        for (uint32_t sourceRank = 0; sourceRank < rankSize; ++sourceRank) {
            waitChunkReadyGe(
                stageReadyFlags, chunkId, sourceRank, rank, rankSize, generation);
        }
    }

    for (uint32_t blockId = 0; blockId < blockCount; ++blockId) {
        uint32_t blockOffsetInChunk = blockId * ubSlotElements;
        uint32_t blockElements =
            (blockOffsetInChunk + ubSlotElements < chunkElements)
            ? ubSlotElements
            : chunkElements - blockOffsetInChunk;
        uint32_t blockElementOffset = chunkElementOffset + blockOffsetInChunk;

        ReduceBlockPrologue<T>(
            stageBank, stageReadyFlags, generation, blockElementOffset, blockElements,
            rank, rankSize, chunkId);
        ReduceBlockMainloop<T>(
            stageBank, stageReadyFlags, generation, blockElementOffset, blockElements,
            ubSlotElements, rank, rankSize, chunkId);
        ReduceBlockEpilogue<T>(outData, blockElementOffset, blockElements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    if (!useDoubleBank) {
        __gm__ int32_t *myChunkDone = stageReadyFlags
            + mk_collective::doneSlot(chunkId, rank, rankSize) * ONE_SHOT_FLAG_STRIDE;
        mk_collective::publishLocalFlag(myChunkDone, generation, rank);
    }
    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

#endif // MEGAKERNEL_ALLREDUCE_H

#endif
