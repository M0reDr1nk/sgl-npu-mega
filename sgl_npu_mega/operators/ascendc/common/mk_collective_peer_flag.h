#pragma once

// Peer flag publish / wait for all_reduce and all_gather.
//
// Protocol (matches aclshmem example in shmem/docs/example):
//   1. Owner PE: signal_op(flag, self) + plain store + dcci  → durable local GM
//   2. Waiter PE: wait_until(shmem_ptr(flag, ownerPe), CMP_GE, expect)
//      (use the local address when ownerPe == myPe; shmem_ptr(self) can be NULL)
//
// Do NOT broadcast signal_op into every PE's copy and wait locally: dumps showed
// remote done slots staying 0 under that pattern while ready sometimes appeared
// to work. wait_until is a GM+dcci level poll (see shmem p2p_sync).

#include "shmem.h"
#include "mk_collective_sync_layout.h"

#if defined(__CCE_AICORE__)
#define MK_PEER_FN __aicore__ __attribute__((always_inline)) inline
#else
#define MK_PEER_FN inline
#endif

namespace mk_collective {

MK_PEER_FN __gm__ int32_t *peerFlagPtr(
    __gm__ int32_t *localFlag,
    uint32_t ownerPe,
    uint32_t myPe)
{
    if (ownerPe == myPe) {
        return localFlag;
    }
    return reinterpret_cast<__gm__ int32_t *>(
        shmem_ptr(localFlag, static_cast<int>(ownerPe)));
}

// Durable local publish of a generation onto a ready/done slot owned by myPe.
MK_PEER_FN void publishLocalFlag(
    __gm__ int32_t *localFlag,
    int32_t generation,
    uint32_t myPe)
{
    shmemx_signal_op(
        localFlag, generation, ACLSHMEM_SIGNAL_SET, static_cast<int>(myPe));
    *localFlag = generation;
#if defined(__CCE_AICORE__)
    dcci(localFlag, SINGLE_CACHE_LINE, CACHELINE_OUT);
#endif
}

// Level-triggered wait on the owner PE's flag word (CMP_GE).
MK_PEER_FN void waitPeerFlagGe(
    __gm__ int32_t *localFlag,
    uint32_t ownerPe,
    uint32_t myPe,
    int32_t expect)
{
    shmem_signal_wait_until(
        peerFlagPtr(localFlag, ownerPe, myPe), ACLSHMEM_CMP_GE, expect);
}

// Non-blocking test on the owner PE's flag word.
MK_PEER_FN int testPeerFlag(
    __gm__ int32_t *localFlag,
    uint32_t ownerPe,
    uint32_t myPe,
    int cmp,
    int32_t expect)
{
    return aclshmem_int32_test(
        peerFlagPtr(localFlag, ownerPe, myPe), cmp, expect);
}

}  // namespace mk_collective

#undef MK_PEER_FN
