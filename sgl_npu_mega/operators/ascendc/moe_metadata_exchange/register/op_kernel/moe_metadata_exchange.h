#pragma once

#include "kernel_operator.h"
#include "shmem.h"

#include "../op_host/moe_metadata_exchange_tiling.h"

namespace MoeMetadataExchange {

using namespace AscendC;

constexpr uint32_t kFlagStride = 16;
constexpr uint32_t kMaxGlobalExperts = 4096;

inline __aicore__ void CopyGmToGm(
    __gm__ int64_t *dst,
    __gm__ int64_t *src,
    uint32_t elements)
{
    LocalTensor<int64_t> local;
    local.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    local.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);

    GlobalTensor<int64_t> srcTensor;
    GlobalTensor<int64_t> dstTensor;
    srcTensor.SetGlobalBuffer(src);
    dstTensor.SetGlobalBuffer(dst);

    const uint32_t bytes = elements * sizeof(int64_t);
    DataCopyExtParams params(1, bytes, 0, 0, 0);
    DataCopyPadExtParams<int64_t> pad(false, 0, 0, 0);
    DataCopyPad(local, srcTensor, params, pad);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(dstTensor, local, params);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

inline __aicore__ void LoadRemoteCumsum(
    LocalTensor<int64_t> &local,
    __gm__ int64_t *remote,
    uint32_t elements)
{
    // The scalar pipeline consumed this same UB region for the previous
    // source rank. Do not let MTE2 overwrite it until those reads finish.
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

    GlobalTensor<int64_t> remoteTensor;
    remoteTensor.SetGlobalBuffer(remote);
    const uint32_t bytes = elements * sizeof(int64_t);
    DataCopyExtParams params(1, bytes, 0, 0, 0);
    DataCopyPadExtParams<int64_t> pad(false, 0, 0, 0);
    DataCopyPad(local, remoteTensor, params, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

inline __aicore__ void Run(
    __gm__ int64_t *localCumsum,
    __gm__ int64_t *cumsumMatrix,
    __gm__ int64_t *stageCumsum,
    __gm__ int32_t *syncShmem,
    const __gm__ mk::operators::MoeMetadataExchangeTilingData *tiling,
    uint32_t tileIdx)
{
    if (tileIdx != 0 || tiling->globalExpertNum > kMaxGlobalExperts) {
        return;
    }

    __gm__ int32_t *ready = syncShmem;
    __gm__ int32_t *done = ready + tiling->rankSize * kFlagStride;
    __gm__ int32_t *epochs = done + tiling->rankSize * kFlagStride;
    const int32_t generation = *epochs + 1;

    CopyGmToGm(stageCumsum, localCumsum, tiling->globalExpertNum);
    shmem_quiet();
    PipeBarrier<PIPE_ALL>();

    // Publish this rank's symmetric staging buffer to every peer. Each peer
    // stores readiness by source rank, so stale flags are rejected by epoch.
    __gm__ int32_t *myReadySlot = ready + tiling->rank * kFlagStride;
    for (uint32_t peer = 0; peer < tiling->rankSize; ++peer) {
        shmemx_signal_op(
            myReadySlot, generation, ACLSHMEM_SIGNAL_SET, peer);
    }
    shmem_quiet();

    for (uint32_t source = 0; source < tiling->rankSize; ++source) {
        __gm__ int32_t *sourceReady = ready + source * kFlagStride;
        shmem_signal_wait_until(
            sourceReady, ACLSHMEM_CMP_EQ, generation);
    }

    LocalTensor<int64_t> remoteLocal;
    remoteLocal.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    remoteLocal.address_.bufferAddr = reinterpret_cast<uint64_t>(0UL);

    for (uint32_t source = 0; source < tiling->rankSize; ++source) {
        __gm__ int64_t *remoteStage = reinterpret_cast<__gm__ int64_t *>(
            shmem_ptr(stageCumsum, source));
        LoadRemoteCumsum(remoteLocal, remoteStage, tiling->globalExpertNum);

        for (uint32_t expert = 0; expert < tiling->globalExpertNum; ++expert) {
            cumsumMatrix[
                static_cast<uint64_t>(expert) * tiling->rankSize + source] =
                    remoteLocal.GetValue(expert);
        }

        // Notify the source only after its full column has been consumed.
        __gm__ int32_t *myDoneSlot = done + tiling->rank * kFlagStride;
        shmemx_signal_op(
            myDoneSlot, generation, ACLSHMEM_SIGNAL_SET, source);
    }
    shmem_quiet();

    const uint32_t outputElements =
        tiling->globalExpertNum * tiling->rankSize;
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < outputElements; i += 8) {
        dcci(cumsumMatrix + i, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }

    // Do not allow this rank to reuse stageCumsum until every peer has read it.
    for (uint32_t peer = 0; peer < tiling->rankSize; ++peer) {
        __gm__ int32_t *peerDone = done + peer * kFlagStride;
        shmem_signal_wait_until(
            peerDone, ACLSHMEM_CMP_EQ, generation);
    }

    for (uint32_t peer = 0; peer < tiling->rankSize; ++peer) {
        __gm__ int32_t *peerEpoch = epochs + peer * kFlagStride;
        *peerEpoch = generation;
        dcci(peerEpoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
}

} // namespace MoeMetadataExchange
