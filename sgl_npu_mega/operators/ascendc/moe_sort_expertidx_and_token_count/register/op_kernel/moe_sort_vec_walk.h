/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file moe_sort_vec_walk.h
 * \brief Vector (MicroAPI/VF) replacement for the scalar expert walk of
 *        MoeSortHistogram::WalkAndWrite, used when the tiling carries
 *        enableMoeSortVecCumsum (env MK_MOE_SORT_VEC_CUMSUM, default ON; set it
 *        to 0/OFF/FALSE to fall back to the scalar walk).
 *
 * WHY
 * The scalar walk is the dominant term of this operator: for nk=512/E=256 it
 * runs ~1244 dependent UB scalar GetValue/SetValue (a monotonic-pointer
 * upper_bound over the sorted ids, then an int64 store per expert) => ~18.6 us
 * of a ~22 us op (79-84% at every nk). This file computes the same three
 * results with vector primitives only:
 *
 *   cumsum[e]        = #{i : sortedIds[i] <= e}          (inclusive, int64 out)
 *   activeExperts[0] = A
 *   activeExperts[1..A] = active expert ids, ascending
 *
 * ALGORITHM (two aligned scratch regions, no misaligned load, no lane shift)
 *   V1  upper_bound per expert, vectorised binary search: one lane per expert,
 *       `rounds` iterations of mid=min((lo+hi)>>1, nk-1), v=ids[mid],
 *       (v<=e) ? lo=mid+1 : hi=mid. The window size shrinks by ceil/floor(s/2)
 *       per round, so ceil(log2(nk))+1 rounds converge every lane. mid is
 *       clamped to nk-1 so the gather never leaves sortedIds[0, nk); a lane
 *       that converged early stays a fixed point (see the clamp proof in the
 *       host test).
 *   V2  active list: count[e] = cumsum[e] - cumsum[e-1] > 0, accumulated by a
 *       scalar pass with a running predecessor and an EARLY EXIT as soon as
 *       cumsum[e] == nk (cumsum is monotone and cumsum[E-1] == nk, so no later
 *       expert can be active). Cost is therefore proportional to the last
 *       active expert id rather than to E, which is what makes the vector walk
 *       a win for small batches with few active experts instead of a
 *       regression. This pass is inherently sequential, so it is not
 *       vectorised; it reads each cumsum word exactly once.
 *   V3  int64 output: an int64 with a value <= nk has the little-endian word
 *       layout [value, 0], so the int64 vector is produced by an interleaved
 *       32-bit store of (value, 0) - no int32->int64 cast needed.
 *
 * DENOTATIONAL EQUIVALENCE
 * The result is a pure function of sortedIds, identical to the scalar walk and
 * to BuildSortedExpertMetadata (same upper_bound and same ascending active
 * list). tests/unit/test_moe_sort_histogram_equivalence.cpp models V1/V2/V3 on
 * the host and cross-checks all three implementations against the operator
 * golden.
 *
 * dav_3510 MicroAPI type rules (learned from the first device compile; keep
 * this list in sync with the intrinsics used below):
 *   - load/store DataCopy: the UB pointer element type must be uint32_t
 *     (vlds/vsts only come in u32/flavor variants here), so every 32-bit
 *     staging pointer is uint32_t. All staged values (counts, ids) are
 *     non-negative and < 2^31, so the bit patterns are identical.
 *   - Arange: the destination register must be int32_t (uint32 is rejected by
 *     SupportType), so ids are aranged as int32 and C-style-cast to
 *     RegTensor<uint32_t> for Squeeze - the exact pattern of
 *     quant_lightning_indexer/.../vf_topk_gather.h:98-105.
 *   - ShiftRights: the shift amount scalar must be int16_t (cf.
 *     SHR_NUM_FOR_BF16 in rms_norm_dynamic_mxfp8/vf/vf_dynamic_quant.h:18) -
 *     it is a BIT shift, not a lane shift; do not use it for lane movement.
 *   - DataCopyGather: index register uint32_t, data pointer element type
 *     matches the destination register (int32 here) - moe_gating_topk.h:693.
 *   - 32-byte alignment: every plain DataCopy(reg<->ub) in this file uses a
 *     32-byte-aligned UB base. The only deliberately unaligned accesses are
 *     StoreUnAlign/StoreUnAlignPost (designed for streaming append).
 */
#ifndef MOE_SORT_VEC_WALK_H
#define MOE_SORT_VEC_WALK_H

// Per-phase isolation debugging (optional). MK_MOE_SORT_VEC_PHASE=1/2/3 at graph
// build time makes the host tiling vectorise ONLY that phase and run the rest
// scalar, for isolating a fault to one phase. Unset (default) = all phases
// vectorised. The kernel reads the packed selection from the tiling data
// (enableMoeSortVecCumsum).
#include "kernel_operator.h"
#include "../op_host/moe_sort_expertidx_and_token_count_tiling.h"

namespace MoeSortExpertIdxAndTokenCount {
using namespace AscendC;

// upper_bound is vectorised over up to 256 experts (4 x 64 lanes); wider expert
// counts keep the scalar walk.
constexpr int64_t MOE_SORT_VEC_WALK_MAX_EXPERTS = TileOps::MOE_SORT_VEC_WALK_MAX_EXPERTS;

// Slack appended to the activeExperts staging buffer. StoreUnAlign writes a
// full 64-lane (256 B) register per chunk starting at byte offset 4; because
// that base is unaligned, the implementation read-modify-writes the 32-byte
// blocks covering [4, 4 + AE*4), and rounding the last block up reaches 28
// bytes past an (AE+1)-word buffer for E=256. One extra 64-lane chunk of slack
// absorbs the rounding (and any StoreUnAlignPost flush tail).
constexpr int64_t MOE_SORT_VEC_WALK_STORE_SLACK = 64;

// The sweep always covers whole 64-lane chunks, so it processes
// AlignUp(experts, 64) bins: bins >= experts are computed too (harmless - their
// cumsum stays at nk, so they never count as active and are never copied out),
// but it means the scratch must be sized for the ALIGNED width, not `experts`.
__aicore__ inline int64_t MoeSortVecWalkAlignedExperts(int64_t experts)
{
    return ((experts + 63) / 64) * 64;
}

// Number of binary-search rounds needed to converge every lane: the window
// shrinks to ceil/floor(size/2) per round, so ceil(log2(nk)) rounds leave a
// window of size 1 and one more closes it.
__aicore__ inline int64_t MoeSortVecWalkRounds(int64_t nk)
{
    int64_t rounds = 1;  // nk == 1 needs exactly one round: mid=0 decides it
    int64_t width = 1;
    while (width < nk) {
        width <<= 1;
        ++rounds;
    }
    return rounds;
}

/* !
 * \brief Vector replacement for the scalar walk.
 * \param sortedIds     [in]  sorted expert ids, nk int32 (UB)
 * \param nk            [in]  number of real rows
 * \param experts       [in]  expert count, <= MOE_SORT_VEC_WALK_MAX_EXPERTS
 * \param cumsumScratch [in/out] alignedExperts int32; holds cumsum[0..AE)
 * \param cumsumOut     [out] alignedExperts int64, inclusive prefix sum (only
 *                       [0, experts) is consumed by the caller)
 * \param activeOut     [out] experts+1 int32, [A, ids...]
 * \return A (active expert count)
 */
__aicore__ inline int32_t MoeSortVecWalk(LocalTensor<int32_t> sortedIds, int64_t nk, int64_t experts,
                                         LocalTensor<int32_t> cumsumScratch, LocalTensor<int64_t> cumsumOut,
                                         LocalTensor<int32_t> activeOut,
                                         bool enableV1, bool enableV2, bool enableV3)
{
    __local_mem__ int32_t *idsPtr = (__local_mem__ int32_t *)sortedIds.GetPhyAddr();
    // Scratch holds the cumsum only: [0, AE).
    __local_mem__ uint32_t *cumPtr = (__local_mem__ uint32_t *)cumsumScratch.GetPhyAddr();
    // int64 output seen as 2 uint32 words per element (little endian: [value, 0]).
    __local_mem__ uint32_t *outU32Ptr = (__local_mem__ uint32_t *)cumsumOut.GetPhyAddr();

    const uint16_t chunks = static_cast<uint16_t>((experts + 63) / 64);
    const uint16_t rounds = static_cast<uint16_t>(MoeSortVecWalkRounds(nk));
    const uint32_t nkU32 = static_cast<uint32_t>(nk);

    // ---- V1: upper_bound(sortedIds, e) per expert, one lane per expert -------
if (enableV1) {
    __VEC_SCOPE__
    {
        for (uint16_t c = 0; c < chunks; ++c) {
            MicroAPI::RegTensor<int32_t> bins;
            MicroAPI::RegTensor<uint32_t> lo;
            MicroAPI::RegTensor<uint32_t> hi;
            MicroAPI::RegTensor<uint32_t> mid;
            MicroAPI::RegTensor<uint32_t> midNext;
            MicroAPI::RegTensor<uint32_t> nkMinus1;
            MicroAPI::RegTensor<uint32_t> idsAtMid;  // Gather dst must be uint32 (precedent: vf_topk_gather.h:118)
            MicroAPI::MaskReg all = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg inLeft;
            MicroAPI::MaskReg midOver;

            MicroAPI::Arange(bins, static_cast<int32_t>(c) * 64);
            MicroAPI::Duplicate(lo, 0u);
            MicroAPI::Duplicate(hi, nkU32);
            MicroAPI::Duplicate(nkMinus1, nkU32 - 1u);
            for (uint16_t r = 0; r < rounds; ++r) {
                // mid = (lo + hi) >> 1, and midNext = mid + 1 for the lo update.
                MicroAPI::Add(mid, lo, hi, all);
                // Shift amount must be int16_t on dav_3510 (SupportType<int> fails).
                MicroAPI::ShiftRights(mid, mid, static_cast<int16_t>(1), all);
                // Clamp (Compare + Select; there is no in-tree MicroAPI::Min).
                MicroAPI::Compare<uint32_t, CMPMODE::GT>(midOver, mid, nkMinus1, all);
                MicroAPI::Select<uint32_t>(mid, nkMinus1, mid, midOver);
                // MicroAPI::Gather (UB-buffer form): the only in-tree 64-lane
                // gather precedent (vf_topk_gather.h:129). Both dst and src are
                // uint32; sortedIds values are non-negative expert ids < 256 so
                // the int32 bit pattern is identical to uint32.
                MicroAPI::Gather(idsAtMid, (__ubuf__ uint32_t *)idsPtr, mid, all);
                MicroAPI::Adds(midNext, mid, 1u, all);
                // ids[mid] <= e  ->  lo = mid + 1, else hi = mid.
                // idsAtMid is uint32; bins is int32 (Arange requirement). The
                // values are non-negative and < 256, so reinterpret idsAtMid as
                // int32 for the compare - same bit pattern.
                MicroAPI::Compare<int32_t, CMPMODE::LE>(
                    inLeft, (MicroAPI::RegTensor<int32_t> &)idsAtMid, bins, all);
                MicroAPI::Select<uint32_t>(lo, midNext, lo, inLeft);
                MicroAPI::Select<uint32_t>(hi, hi, mid, inLeft);
            }
            MicroAPI::DataCopy(cumPtr + static_cast<int64_t>(c) * 64, lo, all);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
} else {
    // V1 disabled - scalar fallback for the cumsum computation.
    // This is the same monotonic-pointer walk as MoeSortHistogram::WalkAndWrite
    // minus the active-expert compaction (which V2 handles separately below).
    {
        int32_t p = 0;
        for (int64_t e = 0; e < experts; ++e) {
            while (p < static_cast<int32_t>(nk) && sortedIds.GetValue(p) <= static_cast<int32_t>(e)) {
                ++p;
            }
            cumsumScratch.SetValue(static_cast<int32_t>(e), p);
        }
        // Zero the aligned tail so V2 sees clean data.
        for (int64_t e = experts; e < MoeSortVecWalkAlignedExperts(experts); ++e) {
            cumsumScratch.SetValue(static_cast<int32_t>(e), 0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    }

    // ---- V2: active list = experts whose count is non-zero -------------------
if (enableV2) {
    // ---- V2: active list ------------------------------------------------
    // count[e] = cumsum[e] - cumsum[e-1] > 0, with cumsum[-1] = 0.
    //
    // This compaction is inherently sequential (a running predecessor), so it
    // stays scalar - and a scalar pass over the cumsum is all that is needed:
    // the previous design also computed a vector 0/1 "hits" mask into a second
    // scratch region and then read it back, which was pure indirection (about
    // 40 vector ops + a sentinel word + a second scratch region for nothing).
    //
    // Early exit makes the cost proportional to ACTIVATION, not to E:
    // cumsum is monotone and cumsum[E-1] == nk, so the first e with
    // cumsum[e] == nk is the last active expert and every later expert has
    // count 0. Small batches with few active experts therefore stop after a
    // handful of iterations instead of always scanning all E.
    //
    // enableV2 selects the early-exit scan (fast) vs a full scan (baseline),
    // which is what the MK_MOE_SORT_VEC_PHASE=2 A/B toggles.
    {
        int32_t activeCount = 0;
        int32_t prev = 0;
        for (int64_t e = 0; e < experts; ++e) {
            const int32_t cur = cumsumScratch.GetValue(static_cast<int32_t>(e));
            if (cur > prev) {
                activeOut.SetValue(1 + activeCount, static_cast<int32_t>(e));
                ++activeCount;
            }
            if (enableV2 && cur >= static_cast<int32_t>(nk)) {
                break;  // cumsum reached nk: no later expert can be active
            }
            prev = cur;
        }
        activeOut.SetValue(0, activeCount);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
} else {
    // V2 disabled - full scan without the early exit (A/B baseline).
    {
        int32_t activeCount = 0;
        int32_t prev = 0;
        for (int64_t e = 0; e < experts; ++e) {
            const int32_t cur = cumsumScratch.GetValue(static_cast<int32_t>(e));
            if (cur > prev) {
                activeOut.SetValue(1 + activeCount, static_cast<int32_t>(e));
                ++activeCount;
            }
            prev = cur;
        }
        activeOut.SetValue(0, activeCount);
    }
    {
        int32_t activeCount = 0;
        for (int64_t e = 0; e < experts; ++e) {
            const int32_t cur = cumsumScratch.GetValue(static_cast<int32_t>(e));
            const int32_t prev = (e == 0) ? 0 : cumsumScratch.GetValue(static_cast<int32_t>(e - 1));
            if (cur > prev) {
                activeOut.SetValue(1 + activeCount, static_cast<int32_t>(e));
                ++activeCount;
            }
        }
        activeOut.SetValue(0, activeCount);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    }

    // ---- V3: int64 cumsum via interleaved (value, 0) 32-bit stores -----------
if (enableV3) {
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> value;
        MicroAPI::RegTensor<uint32_t> zero;
        MicroAPI::MaskReg all = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(zero, 0u);
        for (uint16_t c = 0; c < chunks; ++c) {
            const int64_t offset = static_cast<int64_t>(c) * 64;
            MicroAPI::DataCopy(value, cumPtr + offset);
            MicroAPI::StoreAlign<uint32_t, MicroAPI::StoreDist::DIST_INTLV_B32>(outU32Ptr + offset * 2, value, zero,
                                                                                all);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
} else {
    // V3 disabled - scalar fallback for the int64 cumsum write.
    {
        for (int64_t e = 0; e < experts; ++e) {
            const int32_t v = cumsumScratch.GetValue(static_cast<int32_t>(e));
            cumsumOut.SetValue(e, static_cast<int64_t>(v));
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    }

// Both the vector V2 (scalar compaction above) and the scalar fallback write
// activeOut[0] = activeCount directly, so the return is uniform.
return activeOut.GetValue(0);
}

}  // namespace MoeSortExpertIdxAndTokenCount
#endif  // MOE_SORT_VEC_WALK_H
