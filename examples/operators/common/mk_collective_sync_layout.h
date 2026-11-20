#pragma once

#include <cstddef>
#include <cstdint>

// Shared all_reduce/all_gather symmetric-sync layout.
//
// Per sync tensor (ShmemPersistent, unique bump offset within one Session):
//   ready[part][sourceRank]  — producer finished writing its stage slice
//   done[part][consumerRank] — consumer finished reading that generation
//   epoch[part]              — last completed generation on this PE (plain GM)
//
// Flag traffic uses mk_collective_peer_flag.h: owner PE stores locally; waiters
// poll via shmem_ptr(flag, ownerPe).  Stages share one ShmemRecyclable slot
// (correctness under skew, not a sync hang).
namespace mk_collective {

inline constexpr uint32_t kFlagStride = 16; // int32 words per 64B cacheline slot
inline constexpr uint32_t kMaxRank = 8;

// Device TUs (ccec) outline an ordinary inline function and then fail to link
// it. Force the slot arithmetic into the caller on the AICore path.
#if defined(__CCE_AICORE__)
#define MK_SYNC_FN __aicore__ __attribute__((always_inline)) inline
#else
#define MK_SYNC_FN inline
#endif

MK_SYNC_FN constexpr uint32_t readyOffset(uint32_t rankSize) {
    (void)rankSize;
    return 0;
}

MK_SYNC_FN constexpr uint32_t doneOffset(uint32_t rankSize) {
    return rankSize * rankSize;
}

MK_SYNC_FN constexpr uint32_t epochOffset(uint32_t rankSize) {
    return 2 * rankSize * rankSize;
}

MK_SYNC_FN constexpr uint32_t syncSlotCount(uint32_t rankSize) {
    return epochOffset(rankSize) + rankSize;
}

MK_SYNC_FN constexpr size_t syncBytes(uint32_t rankSize) {
    return static_cast<size_t>(syncSlotCount(rankSize)) * kFlagStride * sizeof(int32_t);
}

MK_SYNC_FN constexpr uint32_t readySlot(uint32_t part, uint32_t sourceRank, uint32_t rankSize) {
    return readyOffset(rankSize) + part * rankSize + sourceRank;
}

MK_SYNC_FN constexpr uint32_t doneSlot(uint32_t part, uint32_t consumerRank, uint32_t rankSize) {
    return doneOffset(rankSize) + part * rankSize + consumerRank;
}

MK_SYNC_FN constexpr uint32_t epochSlot(uint32_t part, uint32_t rankSize) {
    return epochOffset(rankSize) + part;
}

#undef MK_SYNC_FN

} // namespace mk_collective
