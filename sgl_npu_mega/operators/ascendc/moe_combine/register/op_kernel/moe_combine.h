#pragma once

#include "kernel_operator.h"
#include "shmem.h"

#include "../op_host/moe_combine_tiling.h"

namespace MoeCombine {

using namespace AscendC;

constexpr uint32_t kFlagStride = 16;
constexpr int32_t kMaxCopyBytes = 90 * 1024;

inline __aicore__ int64_t CumsumAt(
    __gm__ int64_t *matrix,
    uint32_t expert,
    uint32_t sourceRank,
    uint32_t rankSize)
{
    return matrix[static_cast<uint64_t>(expert) * rankSize + sourceRank];
}

inline __aicore__ int64_t CountAt(
    __gm__ int64_t *matrix,
    uint32_t expert,
    uint32_t sourceRank,
    uint32_t rankSize)
{
    const int64_t end = CumsumAt(matrix, expert, sourceRank, rankSize);
    const int64_t begin = expert == 0
        ? 0
        : CumsumAt(matrix, expert - 1, sourceRank, rankSize);
    return end - begin;
}

inline __aicore__ int64_t PackedOffset(
    __gm__ int64_t *matrix,
    uint32_t expert,
    uint32_t sourceRank,
    uint32_t rankSize)
{
    return expert == 0
        ? 0
        : CumsumAt(matrix, expert - 1, sourceRank, rankSize);
}

inline __aicore__ void CopyGmToGmBytes(
    __gm__ uint8_t *dstBase,
    __gm__ uint8_t *srcBase,
    uint32_t totalBytes)
{
    if (totalBytes == 0) {
        return;
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    AscendC::LocalTensor<uint8_t> buffer0;
    buffer0.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    buffer0.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);
    AscendC::LocalTensor<uint8_t> buffer1;
    buffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    buffer1.address_.bufferAddr = reinterpret_cast<uint64_t>(96 * 1024UL);

    AscendC::GlobalTensor<uint8_t> src;
    AscendC::GlobalTensor<uint8_t> dst;
    src.SetGlobalBuffer(srcBase);
    dst.SetGlobalBuffer(dstBase);

    const uint32_t chunkCount = AscendC::DivCeil(
        totalBytes, static_cast<uint32_t>(kMaxCopyBytes));
    uint32_t pingPong = 0;
    for (uint32_t chunk = 0; chunk < chunkCount; ++chunk) {
        const uint32_t offset = chunk * kMaxCopyBytes;
        const uint32_t currentBytes = offset + kMaxCopyBytes < totalBytes
            ? kMaxCopyBytes
            : totalBytes - offset;
        const AscendC::TEventID eventId = pingPong == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<uint8_t> local = pingPong == 0 ? buffer0 : buffer1;

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        AscendC::DataCopyExtParams copyParams(1, currentBytes, 0, 0, 0);
        AscendC::DataCopyPadExtParams<uint8_t> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(local, src[offset], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
        AscendC::DataCopyPad(dst[offset], local, copyParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        pingPong ^= 1U;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

inline __aicore__ void Run(
    __gm__ uint8_t *localExpertOutput,
    __gm__ int64_t *cumsumMatrix,
    __gm__ uint8_t *returnedOutput,
    __gm__ uint8_t *stageOutput,
    __gm__ int32_t *syncShmem,
    const __gm__ mk::operators::MoeCombineTilingData *tiling,
    uint32_t tileIdx)
{
    if (tileIdx >= tiling->rankSize) {
        return;
    }

    const uint32_t sourcePeer = tileIdx;
    __gm__ int32_t *ready = syncShmem;
    __gm__ int32_t *done = ready + tiling->rankSize * kFlagStride;
    __gm__ int32_t *epochs = done + tiling->rankSize * kFlagStride;
    __gm__ int32_t *localEpoch = epochs + sourcePeer * kFlagStride;
    const int32_t generation = *localEpoch + 1;
    const uint32_t rowBytes = tiling->hiddenSize * sizeof(uint16_t);

    // Unlike local staging in Metadata/Dispatch, Combine PUSHes into a peer's
    // shared payload. The peer may still be in Dispatch reading that same slot.
    // Exchange entry flags before remote writes: each peer must have completed
    // its previous coarse op. Fourth sync bank persists alongside ready/done.
    __gm__ int32_t *entered = epochs + tiling->rankSize * kFlagStride;
    shmemx_signal_op(entered + tiling->rank * kFlagStride,
        generation, ACLSHMEM_SIGNAL_SET, sourcePeer);
    shmem_quiet();
    shmem_signal_wait_until(entered + sourcePeer * kFlagStride,
        ACLSHMEM_CMP_EQ, generation);

    // localExpertOutput is expert-major, then source-rank-major within each
    // expert. Scatter this owner's segments into the source rank's original
    // packed expert order in its symmetric staging buffer.
    __gm__ uint8_t *remoteStage = reinterpret_cast<__gm__ uint8_t *>(
        shmem_ptr(stageOutput, sourcePeer));
    int64_t expertBase = 0;
    const uint32_t firstLocalExpert = tiling->rank * tiling->localExpertNum;
    for (uint32_t localExpert = 0; localExpert < tiling->localExpertNum; ++localExpert) {
        const uint32_t expert = firstLocalExpert + localExpert;
        int64_t prefixBeforeSource = 0;
        int64_t expertTotal = 0;
        for (uint32_t source = 0; source < tiling->rankSize; ++source) {
            const int64_t rows = CountAt(
                cumsumMatrix, expert, source, tiling->rankSize);
            if (source < sourcePeer) {
                prefixBeforeSource += rows;
            }
            expertTotal += rows;
        }

        const int64_t rows = CountAt(
            cumsumMatrix, expert, sourcePeer, tiling->rankSize);
        if (rows > 0) {
            const int64_t inputOffset = expertBase + prefixBeforeSource;
            const int64_t outputOffset = PackedOffset(
                cumsumMatrix, expert, sourcePeer, tiling->rankSize);
            CopyGmToGmBytes(
                remoteStage + outputOffset * rowBytes,
                localExpertOutput + inputOffset * rowBytes,
                static_cast<uint32_t>(rows) * rowBytes);
        }
        expertBase += expertTotal;
    }

    shmem_quiet();
    AscendC::PipeBarrier<PIPE_ALL>();
    __gm__ int32_t *myReadySlot = ready + tiling->rank * kFlagStride;
    shmemx_signal_op(myReadySlot, generation, ACLSHMEM_SIGNAL_SET, sourcePeer);

    // Wait for the peer owner to fill the part of our packed output that it
    // owns, then materialize that disjoint range in ordinary recyclable GM.
    __gm__ int32_t *peerReadySlot = ready + sourcePeer * kFlagStride;
    shmem_signal_wait_until(peerReadySlot, ACLSHMEM_CMP_EQ, generation);

    const uint32_t firstPeerExpert = sourcePeer * tiling->localExpertNum;
    for (uint32_t localExpert = 0; localExpert < tiling->localExpertNum; ++localExpert) {
        const uint32_t expert = firstPeerExpert + localExpert;
        const int64_t rows = CountAt(
            cumsumMatrix, expert, tiling->rank, tiling->rankSize);
        if (rows > 0) {
            const int64_t offset = PackedOffset(
                cumsumMatrix, expert, tiling->rank, tiling->rankSize);
            CopyGmToGmBytes(
                returnedOutput + offset * rowBytes,
                stageOutput + offset * rowBytes,
                static_cast<uint32_t>(rows) * rowBytes);
        }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    __gm__ int32_t *myDoneSlot = done + tiling->rank * kFlagStride;
    shmemx_signal_op(myDoneSlot, generation, ACLSHMEM_SIGNAL_SET, sourcePeer);
    shmem_quiet();
    __gm__ int32_t *peerDoneSlot = done + sourcePeer * kFlagStride;
    shmem_signal_wait_until(peerDoneSlot, ACLSHMEM_CMP_EQ, generation);

    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

} // namespace MoeCombine
