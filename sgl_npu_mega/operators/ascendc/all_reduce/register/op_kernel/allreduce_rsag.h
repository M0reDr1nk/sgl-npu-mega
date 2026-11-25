#pragma once

#include "../op_host/allreduce_tiling.h"

// BS8 TP8 and larger M: first half of the symmetric arena holds the full
// staged input; second half holds this PE's reduced M/rankSize-row shard.
// Every shard row uses the same rank-ordered BF16 accumulation as the
// one-shot implementation.
//
// The reduce helpers below are the pre-publish/consume one-shot variants
// (EQ-generation waits on this PE's own state copy, flags broadcast by
// shmemx_signal_op). The shared allreduce.h helpers on this branch were
// reworked for the publish/consume protocol (mk_collective ready/done/epoch
// slots, CMP_GE peer flags), so RSAG keeps its own self-contained copies.

template <typename T>
inline __aicore__ void RsagReduceBlockPrologue(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t rank)
{
    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // rank 0 是所有 PE 共同的累加起点。这里只保证 rank 0 的 DMA 已发射，
    // 不等待搬运完成，好让 Mainloop 可以继续发射其他 rank 的搬运任务。
    __gm__ int32_t *rankZeroFlag = stageReadyFlags;
    __gm__ int32_t *rankZeroReady =
        reinterpret_cast<__gm__ int32_t *>(shmem_ptr(rankZeroFlag, rank));
    shmem_signal_wait_until(rankZeroReady, ACLSHMEM_CMP_EQ, generation);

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
inline __aicore__ void RsagReduceBlockMainloop(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t ubSlotElements,
    uint32_t rank,
    uint32_t rankSize)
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
                        stageReadyFlags + sourceRank * ONE_SHOT_FLAG_STRIDE;
                    __gm__ int32_t *sourceReady =
                        reinterpret_cast<__gm__ int32_t *>(shmem_ptr(sourceFlag, rank));
                    if (!aclshmem_int32_test(sourceReady, ACLSHMEM_CMP_EQ, generation)) {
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

extern "C" __attribute__((noinline)) __aicore__ void allreduce_rsag_stage_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    auto io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto t = reinterpret_cast<__gm__ AllReduceTilingData *>(args);
    pk_runtime::OperatorWait(sysArgs);
    if (tileI >= t->rankSize) return;
    uint32_t offset, elements;
    GetOneShotChunkInfo(t->len / t->rowSize, t->rowSize, t->rankSize, tileI, offset, elements);
    AscendC::GlobalTensor<bfloat16_t> input, stage;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[0]) + offset);
    stage.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[1]) + offset);
    CopyOneShotGMToGM(stage, input, elements, elements);
    shmem_quiet();
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __attribute__((noinline)) __aicore__ void allreduce_rsag_scatter_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    auto io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto t = reinterpret_cast<__gm__ AllReduceTilingData *>(args);
    pk_runtime::OperatorWait(sysArgs);
    if (tileI >= t->rankSize) return;
    auto ready = reinterpret_cast<__gm__ int32_t *>(io[1]);
    auto epoch = ready + (t->rankSize + tileI) * ONE_SHOT_FLAG_STRIDE;
    // Stale local cacheline from a previous replay could pin an old
    // generation and hang the EQ wait; drop it before reading (same
    // idiom as the publish/consume epoch reads in allreduce.h).
    dcci(epoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    int32_t generation = *epoch + 1;
    auto localReady = ready + t->rank * ONE_SHOT_FLAG_STRIDE;
    if (tileI == 0) shmemx_signal_op(localReady, generation, ACLSHMEM_SIGNAL_SET, t->rank);
    else shmem_signal_wait_until(localReady, ACLSHMEM_CMP_EQ, generation);
    if (tileI != t->rank) shmemx_signal_op(localReady, generation, ACLSHMEM_SIGNAL_SET, tileI);

    // Each of the rankSize scatter tiles owns one contiguous row run of this
    // PE's shard: rows [tileI*rowsPerTile, (tileI+1)*rowsPerTile) of the
    // M/rankSize-row shard, i.e. global rows [rank*rowsPerShard + run, ...).
    // The shard rows are split as evenly as possible (first M/8 % 8 tiles take
    // one extra row); host tiling emits the same irregular tile sizes.
    // One row at a time keeps the per-rank UB slot at the historical 12 KB
    // (width is fixed), so M only changes the row count per tile.
    // Wait/read every input PE before writing the second half of the arena.
    // This also proves all PEs completed their preceding allgather before
    // any PE can overwrite its old reduced shard in the next collective.
    uint32_t totalRows = t->len / t->rowSize;
    uint32_t rowsPerShard = totalRows / t->rankSize;
    uint32_t rowsPerTile = RsagScatterTileRows(rowsPerShard, t->rankSize, tileI);
    uint32_t firstShardRow = RsagScatterTileRowOffset(rowsPerShard, t->rankSize, tileI);
    uint32_t slotElements = GetOneShotUbSize() / t->rankSize / ONE_SHOT_UB_ALIGN_BYTES
        * ONE_SHOT_UB_ALIGN_BYTES / sizeof(bfloat16_t);
    auto shard = reinterpret_cast<GM_ADDR>(io[2]) + t->len * sizeof(bfloat16_t);
    for (uint32_t rowInTile = 0; rowInTile < rowsPerTile; ++rowInTile) {
        uint32_t shardRow = firstShardRow + rowInTile;
        uint32_t offset = (t->rank * rowsPerShard + shardRow) * t->rowSize;
        RsagReduceBlockPrologue<bfloat16_t>(reinterpret_cast<GM_ADDR>(io[0]), ready,
            generation, offset, t->rowSize, t->rank);
        RsagReduceBlockMainloop<bfloat16_t>(reinterpret_cast<GM_ADDR>(io[0]), ready,
            generation, offset, t->rowSize, slotElements, t->rank, t->rankSize);
        ReduceBlockEpilogue<bfloat16_t>(shard, shardRow * t->rowSize, t->rowSize);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    *epoch = generation;
    dcci(epoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

extern "C" __attribute__((noinline)) __aicore__ void allreduce_rsag_publish_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    auto io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto t = reinterpret_cast<__gm__ AllReduceTilingData *>(args);
    pk_runtime::OperatorWait(sysArgs);
    if (tileI != 0) return;
    auto state = reinterpret_cast<__gm__ int32_t *>(io[1]);
    auto ready = state + (2 * t->rankSize + t->rank) * ONE_SHOT_FLAG_STRIDE;
    auto epoch = state + 3 * t->rankSize * ONE_SHOT_FLAG_STRIDE;
    // See scatter: drop a possibly stale local cacheline before the read.
    dcci(epoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    int32_t generation = *epoch + 1;
    // Explicit graph dependencies guarantee all local scatter writes ended.
    // Publish locally once. Gather tiles read the owner's symmetric flag;
    // eight serial remote stores/flushes are unnecessary on this path.
    shmemx_signal_op(ready, generation, ACLSHMEM_SIGNAL_SET, t->rank);
    *epoch = generation;
    dcci(epoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

extern "C" __attribute__((noinline)) __aicore__ void allreduce_rsag_gather_kernel_impl_v2(
    __gm__ const uint64_t *packedArgs, const pk_runtime::NativeSystemArgs *sysArgs)
{
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tileI = sysArgs->blockIdx;
    auto io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto t = reinterpret_cast<__gm__ AllReduceTilingData *>(args);
    pk_runtime::OperatorWait(sysArgs);
    if (tileI >= t->rankSize) return;
    auto state = reinterpret_cast<__gm__ int32_t *>(io[1]);
    auto epoch = state + 3 * t->rankSize * ONE_SHOT_FLAG_STRIDE;
    // Multiple gather tiles (and a sibling publish tile) read this epoch
    // slot written by publish tile 0; invalidate the local line first.
    dcci(epoch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    int32_t generation = *epoch;
    auto ready = state + (2 * t->rankSize + tileI) * ONE_SHOT_FLAG_STRIDE;
    auto ownerReady = reinterpret_cast<__gm__ int32_t *>(shmem_ptr(ready, tileI));
    shmem_signal_wait_until(ownerReady, ACLSHMEM_CMP_EQ, generation);
    auto remoteShard = reinterpret_cast<__gm__ bfloat16_t *>(shmem_ptr(
        reinterpret_cast<GM_ADDR>(io[0]) + t->len * sizeof(bfloat16_t), tileI));
    uint32_t elements = t->len / t->rankSize;
    AscendC::GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(remoteShard);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[3]) + tileI * elements);
    CopyOneShotGMToGM(dst, src, elements, elements);
    AscendC::PipeBarrier<PIPE_ALL>();
}

#define MK_RSAG_ENTRY(name) \
extern "C" __global__ __aicore__ void name() { \
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0); \
    name##_impl_v2(nullptr, &invocation.system); \
}
MK_RSAG_ENTRY(allreduce_rsag_stage_kernel)
MK_RSAG_ENTRY(allreduce_rsag_scatter_kernel)
MK_RSAG_ENTRY(allreduce_rsag_publish_kernel)
MK_RSAG_ENTRY(allreduce_rsag_gather_kernel)
#undef MK_RSAG_ENTRY
