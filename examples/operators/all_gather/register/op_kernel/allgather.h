#ifndef MEGAKERNEL_ALLGATHER_H
#define MEGAKERNEL_ALLGATHER_H

#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allgather_tiling.h"

#ifdef ENABLE_PLATFORM_A3

// A3 keeps the original single-op all_gather implementation.
using namespace AscendC;
constexpr size_t AG_MB_SIZE = 1024 * 1024;
constexpr size_t AG_FLAG_STRIDE = 16;

template<typename T>
inline __aicore__ void ag_CopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    if (ubMoveNum > 90 * 1024) {
        ubMoveNum = 90 * 1024;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    constexpr int32_t BufferNum = 2;
    int tmpBufferSize = 32 * 1024 / sizeof(T);
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = 96 * 1024UL;
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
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

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

inline __aicore__ void all_gather_shmem(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr,
                                        uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i,
                                        uint32_t numTokens)
{
    size_t flag_offset = 99 * AG_MB_SIZE;

    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(shmemPtr + flag_offset);
    __gm__ int32_t* local_flag_ptr = flag_ptr + (i + rankSize) * AG_FLAG_STRIDE;
    int32_t local_flag_value = *local_flag_ptr;

    local_flag_value += 1;
    *local_flag_ptr = local_flag_value;

    // Phase 0: tile 0 把本卡 inData(GM) 拷贝到 shmemPtr(shmem workspace)
    // 之后其他卡通过 shmem_ptr(shmemPtr, i) 读取本卡数据
    {
        // The shmem workspace is reused across forwards.  Synchronize with
        // this invocation's generation; a permanent value of 1 makes every
        // invocation after the first consume stale shmem input.
        __gm__ int32_t* ready_flag = flag_ptr + 2 * rankSize * AG_FLAG_STRIDE;
        if (i == 0) {
            AscendC::GlobalTensor<uint8_t> gm_src;
            gm_src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(inData));
            AscendC::GlobalTensor<uint8_t> shmem_dst;
            shmem_dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(shmemPtr));
            ag_CopyGMToGM<uint8_t>(shmem_dst, gm_src, len, len);
            AscendC::PipeBarrier<PIPE_ALL>();
            shmemx_signal_op(
                ready_flag, local_flag_value,
                ACLSHMEM_SIGNAL_SET, rank);
        } else {
            shmem_signal_wait_until(
                ready_flag, ACLSHMEM_CMP_EQ, local_flag_value);
        }
    }

    shmemx_signal_op(local_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, rank);

    __gm__ int32_t* set_flag_ptr = flag_ptr + rank * AG_FLAG_STRIDE;
    __gm__ int32_t* wait_flag_ptr = flag_ptr + i * AG_FLAG_STRIDE;
    shmemx_signal_op(set_flag_ptr, local_flag_value, ACLSHMEM_SIGNAL_SET, i);
    shmem_signal_wait_until(wait_flag_ptr, ACLSHMEM_CMP_EQ, local_flag_value);

    // ---------------------------------------------------------------------------
    // Scatter rank-major shmem data into token-major output.
    //
    // Input  (shmem_ptr(shmemPtr, i), rank i's shmem chunk): [numTokens, vocabLocal] row-major,
    //   laid out contiguously as
    //     token0[vocabLocal] | token1[vocabLocal] | ... | token(numTokens-1)[vocabLocal]
    //   total bytes = len.
    //
    // Output (outData): [numTokens, vocabSize] row-major where vocabSize =
    //   vocabLocal * rankSize.  Rank i's vocabLocal slice for token t lives at
    //     outData + t * (vocabLocal * rankSize) + i * vocabLocal   (bytes).
    //
    // The old code did a single contiguous copy to `outData + i * len`, which is
    // the rank-major layout [rankSize, numTokens, vocabLocal].  For BS=1
    // (numTokens=1) both layouts coincide; for BS>1 they differ, scrambling
    // per-token logits across the batch (different reqs get different vocab
    // rows).  This produced large divergence from sglang under TP=4 BS>1.
    // ---------------------------------------------------------------------------
    uint32_t perTokenBytes = (numTokens > 0) ? (len / numTokens) : len; // vocabLocal * dtypeSize
    uint32_t outTokenStride = perTokenBytes * rankSize;                 // vocabSize  * dtypeSize

    AscendC::GlobalTensor<uint8_t> src;
    AscendC::GlobalTensor<uint8_t> dst;
    __gm__ uint8_t* srcBase = reinterpret_cast<__gm__ uint8_t*>(shmem_ptr(shmemPtr, i));
    __gm__ uint8_t* dstBase = reinterpret_cast<__gm__ uint8_t*>(outData);

    for (uint32_t t = 0; t < numTokens; ++t) {
        src.SetGlobalBuffer(srcBase + t * perTokenBytes);
        dst.SetGlobalBuffer(dstBase + t * outTokenStride + i * perTokenBytes);
        // perTokenBytes is vocabLocal*2 (bf16).  For Qwen3-30B vocab=151936,
        // vocabLocal=37984, perTokenBytes=75968 — well under the 90KB UB cap
        // inside ag_CopyGMToGM, so it copies in a single pass.
        ag_CopyGMToGM(dst, src, perTokenBytes, perTokenBytes);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

#else  // !ENABLE_PLATFORM_A3

#include "../../../common/mk_collective_sync_layout.h"
#include "../../../common/mk_collective_peer_flag.h"
using namespace AscendC;
constexpr uint32_t AG_A3_UB_SIZE = 90 * 1024;
constexpr uint32_t AG_UB_ALIGN_BYTES = 32;
// DataCopyPad ExtParams.blockLen is bytes. Hardware/instr path commonly saturates at uint16 max;
// GLM lm_head TP=8 slice is M*4840 bytes, so M>=14 (verify BS>=2, MTP=8) exceeds 90KB-capped copies too.
constexpr uint32_t AG_DATACOPY_MAX_BLOCK_LEN = 65535;

inline __aicore__ uint32_t GetAgUbSize()
{
    uint32_t ubSize = AG_A3_UB_SIZE;
#ifdef ENABLE_PLATFORM_A5
    ubSize = AscendC::GetUBSizeInBytes();
#endif
    return ubSize;
}

template<typename T>
inline __aicore__ void ag_CopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    if (elemNum <= 0) {
        return;
    }
    uint32_t ubSize = GetAgUbSize();
    constexpr int32_t BufferNum = 2;
    uint32_t maxChunkBytes = ubSize / BufferNum;
    if (maxChunkBytes > AG_DATACOPY_MAX_BLOCK_LEN) {
        maxChunkBytes = AG_DATACOPY_MAX_BLOCK_LEN;
    }
    maxChunkBytes = maxChunkBytes / AG_UB_ALIGN_BYTES * AG_UB_ALIGN_BYTES;
    if (maxChunkBytes < AG_UB_ALIGN_BYTES) {
        maxChunkBytes = AG_UB_ALIGN_BYTES;
    }
    const int32_t maxElems = static_cast<int32_t>(maxChunkBytes / sizeof(T));
    if (ubMoveNum > maxElems) {
        ubMoveNum = maxElems;
    }
    if (ubMoveNum <= 0) {
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    uint64_t tmpBufferOffset = ubSize / BufferNum;
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = reinterpret_cast<uint64_t>(tmpBufferOffset);

    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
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

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

inline __aicore__ void all_gather_shmem(
    GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, GM_ADDR syncPtr,
    uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i, uint32_t numTokens)
{
    __gm__ int32_t *flagPtr = reinterpret_cast<__gm__ int32_t *>(syncPtr);
    __gm__ int32_t *localEpoch =
        flagPtr + mk_collective::epochSlot(i, rankSize) * mk_collective::kFlagStride;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    const int32_t generation = *localEpoch + 1;
    const int32_t previousGeneration = generation - 1;
    if (previousGeneration > 0) {
        for (uint32_t consumer = 0; consumer < rankSize; ++consumer) {
            __gm__ int32_t *sliceDone =
                flagPtr + mk_collective::doneSlot(rank, consumer, rankSize) * mk_collective::kFlagStride;
            mk_collective::waitPeerFlagGe(sliceDone, consumer, rank, previousGeneration);
        }
    }

    // Publish this tile's slice before consuming, avoiding an intra-op wait on
    // a sibling tile that may be queued behind it on the same AIV.
    const uint32_t sliceBytes = len / rankSize;
    const uint32_t begin = i * sliceBytes;
    const uint32_t mine = (i + 1 >= rankSize) ? (len - begin) : sliceBytes;
    if (mine > 0) {
        AscendC::GlobalTensor<uint8_t> src;
        AscendC::GlobalTensor<uint8_t> dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(inData) + begin);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(shmemPtr) + begin);
        ag_CopyGMToGM<uint8_t>(dst, src, mine, mine);
        shmem_quiet();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __gm__ int32_t *mySliceReady =
        flagPtr + mk_collective::readySlot(i, rank, rankSize) * mk_collective::kFlagStride;
    mk_collective::publishLocalFlag(mySliceReady, generation, rank);

    for (uint32_t slice = 0; slice < rankSize; ++slice) {
        __gm__ int32_t *remoteSlice =
            flagPtr + mk_collective::readySlot(slice, i, rankSize) * mk_collective::kFlagStride;
        mk_collective::waitPeerFlagGe(remoteSlice, i, rank, generation);
    }

    const uint32_t perTokenBytes = (numTokens > 0) ? (len / numTokens) : len;
    const uint32_t outTokenStride = perTokenBytes * rankSize;
    AscendC::GlobalTensor<uint8_t> src;
    AscendC::GlobalTensor<uint8_t> dst;
    __gm__ uint8_t *srcBase = reinterpret_cast<__gm__ uint8_t *>(shmem_ptr(shmemPtr, i));
    __gm__ uint8_t *dstBase = reinterpret_cast<__gm__ uint8_t *>(outData);
    for (uint32_t token = 0; token < numTokens; ++token) {
        src.SetGlobalBuffer(srcBase + token * perTokenBytes);
        dst.SetGlobalBuffer(dstBase + token * outTokenStride + i * perTokenBytes);
        ag_CopyGMToGM(dst, src, perTokenBytes, perTokenBytes);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    __gm__ int32_t *mySliceDone =
        flagPtr + mk_collective::doneSlot(i, rank, rankSize) * mk_collective::kFlagStride;
    mk_collective::publishLocalFlag(mySliceDone, generation, rank);
    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

// Publish writes this tile's byte slice and signals.  It does not wait for
// the other slices: those tiles may be queued behind this one on the same
// static AIV.  Consume waits for every slice of the source rank, then scatters.
// Local publish tiles are already finished by the tile-graph barrier.
inline __aicore__ void all_gather_publish_stage(GM_ADDR inData, GM_ADDR shmemPtr,
                                        GM_ADDR syncPtr,
                                        uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i)
{
    // 每个 tile 只拷自己那一段字节，地址互不重叠，所以不再等 tile 0。
    // 本 rank 的整个 stage 由所有 tile 共同写完，并统一被对端 tile `rank`
    // 消费；因此每个 tile 在写下一轮切片前都要等本 rank stage 的 done。
    // 等待发生在下一轮写前，不在本轮退出时，避免重新引入跨 rank 的
    // sibling FIFO 依赖。
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(syncPtr);
    const uint32_t epochSlot = mk_collective::epochSlot(i, rankSize);
    __gm__ int32_t* localEpoch =
        flag_ptr + epochSlot * mk_collective::kFlagStride;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    int32_t generation = *localEpoch + 1;
    const int32_t previousGeneration = generation - 1;
    if (previousGeneration > 0) {
        for (uint32_t consumer = 0; consumer < rankSize; ++consumer) {
            __gm__ int32_t* sliceDone =
                flag_ptr + mk_collective::doneSlot(rank, consumer, rankSize) * mk_collective::kFlagStride;
            mk_collective::waitPeerFlagGe(sliceDone, consumer, rank, previousGeneration);
        }
    }

    uint32_t sliceBytes = len / rankSize;
    uint32_t begin = i * sliceBytes;
    uint32_t mine = (i + 1 >= rankSize) ? (len - begin) : sliceBytes;
    if (mine > 0) {
        AscendC::GlobalTensor<uint8_t> gm_src;
        gm_src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(inData) + begin);
        AscendC::GlobalTensor<uint8_t> shmem_dst;
        shmem_dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(shmemPtr) + begin);
        ag_CopyGMToGM<uint8_t>(shmem_dst, gm_src, mine, mine);
        shmem_quiet();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __gm__ int32_t* mySliceReady =
        flag_ptr + mk_collective::readySlot(i, rank, rankSize) * mk_collective::kFlagStride;
    mk_collective::publishLocalFlag(mySliceReady, generation, rank);
}

inline __aicore__ void all_gather_consume_stage(GM_ADDR outData, GM_ADDR shmemPtr,
                                        GM_ADDR syncPtr,
                                        uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i,
                                        uint32_t numTokens)
{
    __gm__ int32_t* flag_ptr = (__gm__ int32_t*)(syncPtr);
    const uint32_t epochSlot = mk_collective::epochSlot(i, rankSize);
    __gm__ int32_t* localEpoch =
        flag_ptr + epochSlot * mk_collective::kFlagStride;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    // Publish did not advance epoch.  Both waves of this invocation share it.
    int32_t generation = *localEpoch + 1;
    // Wait until source rank `i` has published every slice (ready lives on PE i).
    for (uint32_t slice = 0; slice < rankSize; ++slice) {
        __gm__ int32_t* remoteSlice =
            flag_ptr + mk_collective::readySlot(slice, i, rankSize) * mk_collective::kFlagStride;
        mk_collective::waitPeerFlagGe(remoteSlice, /*ownerPe=*/i, rank, generation);
    }

    // ---------------------------------------------------------------------------
    // Scatter rank-major shmem data into token-major output.
    //
    // Input  (shmem_ptr(shmemPtr, i), rank i's shmem chunk): [numTokens, vocabLocal] row-major,
    //   laid out contiguously as
    //     token0[vocabLocal] | token1[vocabLocal] | ... | token(numTokens-1)[vocabLocal]
    //   total bytes = len.
    //
    // Output (outData): [numTokens, vocabSize] row-major where vocabSize =
    //   vocabLocal * rankSize.  Rank i's vocabLocal slice for token t lives at
    //     outData + t * (vocabLocal * rankSize) + i * vocabLocal   (bytes).
    //
    // The old code did a single contiguous copy to `outData + i * len`, which is
    // the rank-major layout [rankSize, numTokens, vocabLocal].  For BS=1
    // (numTokens=1) both layouts coincide; for BS>1 they differ, scrambling
    // per-token logits across the batch (different reqs get different vocab
    // rows).  This produced large divergence from sglang under TP=4 BS>1.
    // ---------------------------------------------------------------------------
    uint32_t perTokenBytes = (numTokens > 0) ? (len / numTokens) : len; // vocabLocal * dtypeSize
    uint32_t outTokenStride = perTokenBytes * rankSize;                 // vocabSize  * dtypeSize

    AscendC::GlobalTensor<uint8_t> src;
    AscendC::GlobalTensor<uint8_t> dst;
    __gm__ uint8_t* srcBase = reinterpret_cast<__gm__ uint8_t*>(shmem_ptr(shmemPtr, i));
    __gm__ uint8_t* dstBase = reinterpret_cast<__gm__ uint8_t*>(outData);

    for (uint32_t t = 0; t < numTokens; ++t) {
        src.SetGlobalBuffer(srcBase + t * perTokenBytes);
        dst.SetGlobalBuffer(dstBase + t * outTokenStride + i * perTokenBytes);
        // perTokenBytes is vocabLocal*2 (bf16). GLM-5.2 TP=8 is 38720; Qwen3-30B
        // TP=4 is 75968. ag_CopyGMToGM splits at min(UB/2, 65535).
        ag_CopyGMToGM(dst, src, perTokenBytes, perTokenBytes);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // Release the source slice after this tile has consumed it.  Do not wait
    // for the other consumers here: every tile checks the previous generation
    // at the start of its next invocation, before overwriting its own slice.
    __gm__ int32_t* mySliceDone =
        flag_ptr + mk_collective::doneSlot(i, rank, rankSize) * mk_collective::kFlagStride;
    mk_collective::publishLocalFlag(mySliceDone, generation, rank);
    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

#endif  // ENABLE_PLATFORM_A3

#endif
