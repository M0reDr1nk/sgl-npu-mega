#pragma once

#include "kernel_operator.h"
#include "shmem.h"

#include "../op_host/moe_dispatch_tiling.h"

namespace MoeDispatch {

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

inline __aicore__ int64_t SendOffset(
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

    const uint32_t chunkCount = AscendC::DivCeil(totalBytes, static_cast<uint32_t>(kMaxCopyBytes));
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

inline __aicore__ void WriteLocalMetadata(
    __gm__ int64_t *cumsumMatrix,
    __gm__ int64_t *localExpertCumsum,
    __gm__ int32_t *localActiveExperts,
    const __gm__ mk::operators::MoeDispatchTilingData *tiling)
{
    int64_t cumulative = 0;
    int32_t activeCount = 0;
    localActiveExperts[0] = 0;
    for (uint32_t i = 1; i <= tiling->localExpertNum; ++i) {
        localActiveExperts[i] = 0;
    }

    const uint32_t firstExpert = tiling->rank * tiling->localExpertNum;
    for (uint32_t localExpert = 0; localExpert < tiling->localExpertNum; ++localExpert) {
        const uint32_t expert = firstExpert + localExpert;
        int64_t expertTotal = 0;
        for (uint32_t source = 0; source < tiling->rankSize; ++source) {
            expertTotal += CountAt(cumsumMatrix, expert, source, tiling->rankSize);
        }
        cumulative += expertTotal;
        localExpertCumsum[localExpert] = cumulative;
        if (expertTotal > 0) {
            localActiveExperts[++activeCount] = static_cast<int32_t>(localExpert);
        }
    }
    localActiveExperts[0] = activeCount;
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < tiling->localExpertNum; i += 8) {
        dcci(localExpertCumsum + i, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    for (uint32_t i = 0; i <= tiling->localExpertNum; i += 16) {
        dcci(localActiveExperts + i, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
}

inline __aicore__ void Run(
    __gm__ uint8_t *expandedX,
    __gm__ uint8_t *expandedScale,
    __gm__ int64_t *cumsumMatrix,
    __gm__ uint8_t *recvX,
    __gm__ uint8_t *recvScale,
    __gm__ int64_t *localExpertCumsum,
    __gm__ int32_t *localActiveExperts,
    __gm__ uint8_t *stageX,
    __gm__ uint8_t *stageScale,
    __gm__ int32_t *syncShmem,
    const __gm__ mk::operators::MoeDispatchTilingData *tiling,
    uint32_t tileIdx)
{
    if (tileIdx >= tiling->rankSize) {
        return;
    }

    const uint32_t peer = tileIdx;
    __gm__ int32_t *ready = syncShmem;
    __gm__ int32_t *done = ready + tiling->rankSize * kFlagStride;
    __gm__ int32_t *epochs = done + tiling->rankSize * kFlagStride;
    __gm__ int32_t *localEpoch = epochs + peer * kFlagStride;
    const int32_t generation = *localEpoch + 1;

    if (tileIdx == 0) {
        WriteLocalMetadata(
            cumsumMatrix, localExpertCumsum, localActiveExperts, tiling);
    }

    // Publish the contiguous expert-owner slice produced by this rank for peer.
    const uint32_t firstPeerExpert = peer * tiling->localExpertNum;
    const uint32_t lastPeerExpert = firstPeerExpert + tiling->localExpertNum - 1;
    const int64_t publishBegin = SendOffset(
        cumsumMatrix, firstPeerExpert, tiling->rank, tiling->rankSize);
    const int64_t publishEnd = CumsumAt(
        cumsumMatrix, lastPeerExpert, tiling->rank, tiling->rankSize);
    const uint32_t publishRows = static_cast<uint32_t>(publishEnd - publishBegin);
    const uint32_t tokenRowBytes = tiling->hiddenSize;
    const uint32_t scaleRowBytes = tiling->scaleGroupsPerRow * 2;

    CopyGmToGmBytes(
        stageX + publishBegin * tokenRowBytes,
        expandedX + publishBegin * tokenRowBytes,
        publishRows * tokenRowBytes);
    CopyGmToGmBytes(
        stageScale + publishBegin * scaleRowBytes,
        expandedScale + publishBegin * scaleRowBytes,
        publishRows * scaleRowBytes);
    shmem_quiet();
    AscendC::PipeBarrier<PIPE_ALL>();

    // On peer, the same symmetric offset is ready[tiling->rank].
    __gm__ int32_t *myReadySlot = ready + tiling->rank * kFlagStride;
    shmemx_signal_op(
        myReadySlot, generation, ACLSHMEM_SIGNAL_SET, peer);

    // Wait until peer has published the slice that belongs to this rank.
    __gm__ int32_t *peerReadySlot = ready + peer * kFlagStride;
    shmem_signal_wait_until(
        peerReadySlot, ACLSHMEM_CMP_EQ, generation);

    __gm__ uint8_t *remoteStageX = reinterpret_cast<__gm__ uint8_t *>(
        shmem_ptr(stageX, peer));
    __gm__ uint8_t *remoteStageScale = reinterpret_cast<__gm__ uint8_t *>(
        shmem_ptr(stageScale, peer));

    int64_t expertBase = 0;
    const uint32_t firstLocalExpert = tiling->rank * tiling->localExpertNum;
    for (uint32_t localExpert = 0; localExpert < tiling->localExpertNum; ++localExpert) {
        const uint32_t expert = firstLocalExpert + localExpert;
        int64_t prefixBeforePeer = 0;
        int64_t expertTotal = 0;
        for (uint32_t source = 0; source < tiling->rankSize; ++source) {
            const int64_t sourceCount = CountAt(
                cumsumMatrix, expert, source, tiling->rankSize);
            if (source < peer) {
                prefixBeforePeer += sourceCount;
            }
            expertTotal += sourceCount;
        }

        const int64_t rows = CountAt(cumsumMatrix, expert, peer, tiling->rankSize);
        if (rows > 0) {
            const int64_t sourceOffset = SendOffset(
                cumsumMatrix, expert, peer, tiling->rankSize);
            const int64_t recvOffset = expertBase + prefixBeforePeer;
            CopyGmToGmBytes(
                recvX + recvOffset * tokenRowBytes,
                remoteStageX + sourceOffset * tokenRowBytes,
                static_cast<uint32_t>(rows) * tokenRowBytes);
            CopyGmToGmBytes(
                recvScale + recvOffset * scaleRowBytes,
                remoteStageScale + sourceOffset * scaleRowBytes,
                static_cast<uint32_t>(rows) * scaleRowBytes);
        }
        expertBase += expertTotal;
    }

    AscendC::PipeBarrier<PIPE_ALL>();

    // Tell peer that this rank has finished reading peer's stage slice.
    __gm__ int32_t *myDoneSlot = done + tiling->rank * kFlagStride;
    shmemx_signal_op(
        myDoneSlot, generation, ACLSHMEM_SIGNAL_SET, peer);
    shmem_quiet();

    // Protect this tile's outbound stage slice from workspace reuse.
    __gm__ int32_t *peerDoneSlot = done + peer * kFlagStride;
    shmem_signal_wait_until(
        peerDoneSlot, ACLSHMEM_CMP_EQ, generation);

    *localEpoch = generation;
    dcci(localEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

} // namespace MoeDispatch
