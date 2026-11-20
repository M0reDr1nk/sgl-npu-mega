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
 * \file moe_sort_histogram.h
 * \brief Single-core vectorized fast path of moe_sort_expertidx_and_token_count.
 *        Parameterized over (n, k, E): any n*k that fits one Sort pass in UB
 *        (tiling gates at MOE_SORT_HISTOGRAM_MAX_NK), any top-k k >= 1 and any
 *        expert range [expertStart, expertEnd) with expertStart == 0.
 *
 * Why a separate path: the generic path sorts on ONE AIV and then runs three
 * long scalar GetValue/SetValue loops (n*k iterations of integer div/mod for
 * the K-major inverse map, plus the per-expert count scan), which sits on the
 * critical path of moe_init_routing_v3 and the qbmm_v4_cube_only GEMMs.
 * This path replaces every scalar hot loop with Sort/vector primitives while
 * keeping the EXACT original schedule shape (1 core x 1 launched tile - a tile
 * is one execution of an output partition, not one per output; see
 * TileOps::MOE_SORT_HISTOGRAM_TILE_COUNT), so it does not perturb blockDim or
 * the static CSR layout. An 8-tile variant was tried and reverted: it changed
 * the graph-wide launch width and repeatedly triggered an unrelated
 * static-scheduling latent fault (507015 / L0A ECC).
 *
 * Pipeline (runs entirely on tile 0):
 *   1. CopyIn        expertIdx[nk] + arange payload.
 *   2. SortByExpert  Sort<float, true> keyed by expertId, payload = flat idx —
 *                    the exact legacy pipeline so equal-expert tie-breaking
 *                    matches the single-core legacy path bit-for-bit. The tail
 *                    [nk, sortNum) is padded with MIN_FP32 so the real entries
 *                    sort first (descending on the negated key).
 *   3. ComputeKMajor kMajor = (f%k)*n + f/k with an exact fp32 floor-div
 *                    (reciprocal product + one residual correction), pure
 *                    vector ops (no integer division; scalar Mul is broadcast
 *                    via Muls on fp32 because this CANN has no scalar int Mul
 *                    overload).
 *   4. WalkAndWrite  seg0/seg1 bulk copies; one pass over E experts with a
 *                    monotonic pointer gives cumsum (upper_bound semantics)
 *                    and the active-expert list.
 *   5. SortByKMajor  second Sort keyed by kMajor, payload = arange(dst):
 *                    the extracted payload IS expandedRowIdx in order.
 *   6. FinalWrites   expandedRowIdx, activeExperts, expertTotalCount.
 *
 * Output contract (identical to the single-core legacy path; golden in the
 * example test = stable_sort by (expertId, flatIdx) + inclusive prefix sum):
 *   workspace [0, nk)                sortedExpertIds      (segment 0)
 *   workspace [nk, 2*nk)             dst -> src flat idx  (segment 1, init_routing_v3)
 *   workspace [2*nk + Align(E)]      expertTotalCount (= nk)
 *   expandedRowIdx[(f%k)*n + f/k] = dst(f)               (K-major inverse)
 *   expertTokensCountOrCumsum[e]   = #{i: sortedIds[i] <= e}
 *   activeExperts                  = [A, active expert ids ascending]
 *
 * UB budget (must match the tiling gate estimate in GetPlatformInfo):
 *   queues in/out 8B*sortNum each, temp/sorted GetSortLen floats each
 *   (sized 2*sortNum), keys 4B*sortNum, kMajor work 8B*sortNum, plus the
 *   cumsum/active/scalar stages ~12B*E.
 */
#ifndef MOE_SORT_HISTOGRAM_H
#define MOE_SORT_HISTOGRAM_H

#include "kernel_operator.h"
#include "moe_common.h"
#include "moe_sort_vec_walk.h"

namespace MoeSortExpertIdxAndTokenCount {
using namespace AscendC;

class MoeSortHistogram {
public:
    __aicore__ inline MoeSortHistogram(){};
    __aicore__ inline void Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum,
        GM_ADDR activeExperts, GM_ADDR workspace, const MoeSortExpertIdxAndTokenCountTilingData *tilingData,
        TPipe *tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline LocalTensor<float> SortByExpert();
    __aicore__ inline void ComputeKMajor(LocalTensor<float> outLocal);
    __aicore__ inline void WalkAndWrite(LocalTensor<float> outLocal);
    __aicore__ inline void SortByKMajor();
    __aicore__ inline void FinalWrites();

private:
    int64_t nk_;         // n * k (real rows)
    int64_t sortNum_;    // Ceil(nk, 32) * 32: Sort works in 32-key repeats
    int64_t sortRepeat_; // sortNum / 32
    int64_t n_;          // token count
    int64_t k_;          // top-k
    int64_t expertNum_;  // expertEnd - expertStart (expertStart == 0 gated)
    float invK_;
    float kF_;
    float nF_;

    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<int32_t> seg0Gm_;        // workspace + 0
    GlobalTensor<int32_t> seg1Gm_;        // workspace + Align(nk,4)
    GlobalTensor<int32_t> totalCountGm_;  // workspace + Align(nk,4)*2 + Align(E,4)
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<int64_t> cumsumGm_;
    GlobalTensor<int32_t> activeExpertsGm_;

    TPipe *pipe_;
    TQue<QuePosition::VECIN, 1> sortInQueue_;   // [expertIdx | payload] then [kMajor | payload]
    TQue<QuePosition::VECOUT, 1> sortOutQueue_; // [sortedIds | dstToSrc] then [kMajor keys | expandedRowIdx]
    TBuf<TPosition::VECCALC> tempBuffer_;
    TBuf<TPosition::VECCALC> sortedBuffer_;
    TBuf<TPosition::VECCALC> keysBuffer_;       // sort-1/2 keys (negated for Sort<float,true>)
    TBuf<TPosition::VECCALC> workIBuffer_;      // 2*sortNum int32: floor-div token + correction
    TBuf<TPosition::VECCALC> cumsumStageBuf_;   // E int64
    TBuf<TPosition::VECCALC> activeStageBuf_;   // E+1 int32, [0] = activeCount
    TBuf<TPosition::VECCALC> scalarStageBuf_;   // 1 int32
    // Vector-walk scratch: MOE_SORT_VEC_WALK_PAD zeroed words followed by E int32
    // cumsum words. Allocated only when the vector walk is enabled.
    TBuf<TPosition::VECCALC> cumsumScratchBuf_;
    bool vecCumsum_ = false;
    bool vecV1_ = false;
    bool vecV2_ = false;
    bool vecV3_ = false;
};

__aicore__ inline void MoeSortHistogram::Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx,
    GM_ADDR expertTokensCountOrCumsum, GM_ADDR activeExperts, GM_ADDR workspace,
    const MoeSortExpertIdxAndTokenCountTilingData *tilingData, TPipe *tPipe)
{
    const int64_t alignedNk = Align(tilingData->n * tilingData->k, sizeof(int32_t));
    pipe_ = tPipe;

    n_ = tilingData->n;
    k_ = tilingData->k;
    nk_ = n_ * k_;
    sortNum_ = Ceil(nk_, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    sortRepeat_ = sortNum_ / ONE_REPEAT_SORT_NUM;
    expertNum_ = tilingData->actualExpertNum;
    kF_ = static_cast<float>(k_);
    nF_ = static_cast<float>(n_);
    invK_ = 1.0f / kF_;

    expertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expertIdx, nk_);
    seg0Gm_.SetGlobalBuffer((__gm__ int32_t *)workspace, nk_);
    seg1Gm_.SetGlobalBuffer((__gm__ int32_t *)workspace + alignedNk, nk_);
    totalCountGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + alignedNk * 2 +
                                      Align(tilingData->actualExpertNum, sizeof(int32_t)),
                                  1);
    expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx, nk_);
    cumsumGm_.SetGlobalBuffer((__gm__ int64_t *)expertTokensCountOrCumsum, expertNum_);
    activeExpertsGm_.SetGlobalBuffer((__gm__ int32_t *)activeExperts, expertNum_ + 1);

    // Vector walk (MK_MOE_SORT_VEC_CUMSUM, default ON). The tiling packs the phase
    // selection into enableMoeSortVecCumsum:
    //   bit 0: master switch (1 = vec walk on)
    //   bit 1: V1 only (upper_bound)
    //   bit 2: V2 only (compaction)
    //   bit 3: V3 only (int64 write)
    // bit 0 set with no phase bits = all phases vectorised.
    const int64_t vecMode = tilingData->enableMoeSortVecCumsum;
    // The tiling already applied any nk lower bound (MK_MOE_SORT_VEC_MIN_NK,
    // default none); the kernel only re-checks the geometric preconditions it
    // needs for the vector code itself.
    vecCumsum_ = (vecMode & 1) == 1 && expertNum_ >= 1 &&
        expertNum_ <= MOE_SORT_VEC_WALK_MAX_EXPERTS && nk_ >= 1;
    vecV1_ = vecCumsum_ && (vecMode & 0xE) == 0 || (vecMode & 0x2) != 0;
    vecV2_ = vecCumsum_ && (vecMode & 0xE) == 0 || (vecMode & 0x4) != 0;
    vecV3_ = vecCumsum_ && (vecMode & 0xE) == 0 || (vecMode & 0x8) != 0;
    const int64_t cumsumStageExperts =
        vecCumsum_ ? MoeSortVecWalkAlignedExperts(expertNum_) : expertNum_;

    // Same base sizing as MoeSortOneCore: sortNum int32 keys + sortNum uint32
    // payload per queue. temp/sorted hold GetSortLen floats (= 2*sortNum).
    int64_t kvBuffSize = sortNum_ * sizeof(int32_t) * 2;
    pipe_->InitBuffer(sortInQueue_, 1, kvBuffSize);
    pipe_->InitBuffer(sortOutQueue_, 1, kvBuffSize);
    pipe_->InitBuffer(tempBuffer_, GetSortLen<float>(sortNum_) * sizeof(float));
    pipe_->InitBuffer(sortedBuffer_, GetSortLen<float>(sortNum_) * sizeof(float));
    pipe_->InitBuffer(keysBuffer_, sortNum_ * sizeof(float));
    pipe_->InitBuffer(workIBuffer_, sortNum_ * sizeof(int32_t) * 2);
    pipe_->InitBuffer(cumsumStageBuf_, cumsumStageExperts * sizeof(int64_t));
    // activeStageBuf_ must hold AlignUp(expertNum_,64)+1 int32 when the vector
    // walk is on: each 64-lane Squeeze chunk StoreUnAlaigns a full 64-element
    // register into [1 + c*64, 1 + c*64 + 63], so the tail past expertNum_ is
    // written too. The GM copy in FinalWrites still uses only expertNum_+1.
    // StoreUnAlign appends a full 64-lane register per chunk at actPtr+1 (byte
    // offset 4). Because the destination is unaligned, the hardware has to
    // read-modify-write the 32-byte blocks that cover the written range, which
    // for the LAST chunk extends to (4 + AE*4) rounded up to a block boundary:
    // 28 bytes past an (AE+1)-word buffer for E=256. That UB overflow traps
    // with 507015. Reserve one extra 64-lane chunk of slack so the rounded
    // write stays inside the allocation.
    const int64_t activeStageExperts =
        vecCumsum_
            ? (MoeSortVecWalkAlignedExperts(expertNum_) + 1 + MOE_SORT_VEC_WALK_STORE_SLACK)
            : (expertNum_ + 1);
    pipe_->InitBuffer(activeStageBuf_, activeStageExperts * sizeof(int32_t));
    pipe_->InitBuffer(scalarStageBuf_, sizeof(int32_t));
    if (vecCumsum_) {
        // The vector walk stages the cumsum only; V2 reads it directly with a
        // running predecessor (no shifted copy region any more).
        pipe_->InitBuffer(cumsumScratchBuf_, cumsumStageExperts * sizeof(int32_t));
    }

}

__aicore__ inline void MoeSortHistogram::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortInQueue_.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(1),
        static_cast<uint32_t>(nk_ * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    // Payload = flat index over the full sort window; padded entries carry
    // indices >= nk and sort behind every real row (MIN_FP32 keys).
    ArithProgression<int32_t>(inLocal[sortNum_], 0, 1, sortNum_);
    sortInQueue_.EnQue(inLocal);
}

__aicore__ inline LocalTensor<float> MoeSortHistogram::SortByExpert()
{
    LocalTensor<int32_t> inLocal = sortInQueue_.DeQue<int32_t>();
    LocalTensor<float> keysFp32 = inLocal[0].ReinterpretCast<float>();

    Cast(keysFp32, inLocal[0], RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(keysFp32, keysFp32, (float)-1, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    if (sortNum_ > nk_) {
        Duplicate(keysFp32[nk_], MIN_FP32, sortNum_ - nk_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer_.Get<float>(GetSortLen<float>(sortNum_));
    Concat(concatLocal, keysFp32, tempTensor, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> sortedLocal = sortedBuffer_.Get<float>(GetSortLen<float>(sortNum_));
    LocalTensor<uint32_t> payloadU32 = inLocal[sortNum_].ReinterpretCast<uint32_t>();
    Sort<float, true>(sortedLocal, concatLocal, payloadU32, tempTensor, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> outLocal = sortOutQueue_.AllocTensor<float>();
    LocalTensor<float> sortedKeys = outLocal[0];
    LocalTensor<uint32_t> sortedPayload = outLocal[sortNum_].ReinterpretCast<uint32_t>();
    Extract(sortedKeys, sortedPayload, sortedLocal, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();
    // Negate / narrow back only the real rows: the padded tail is MIN_FP32 and
    // must never reach an int32 Cast (it would overflow).
    Muls(sortedKeys, sortedKeys, (float)-1, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    // In-place narrowing, same as MoeSortOneCore::SortCompute.
    Cast(outLocal[0].ReinterpretCast<int32_t>(), sortedKeys, RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    // No EnQue: the buffer is handed to the later phases directly and freed in
    // WalkAndWrite (Alloc/Free pairing only, like InitMoeMrgSort).
    sortInQueue_.FreeTensor(inLocal);
    return outLocal;
}

__aicore__ inline void MoeSortHistogram::ComputeKMajor(LocalTensor<float> outLocal)
{
    LocalTensor<int32_t> dstToSrc = outLocal[sortNum_].ReinterpretCast<int32_t>();

    // Input queue is free again: [kMajor keys | token scratch].
    LocalTensor<int32_t> inLocal = sortInQueue_.AllocTensor<int32_t>();
    LocalTensor<float> fF = inLocal[0].ReinterpretCast<float>();
    LocalTensor<int32_t> workI = workIBuffer_.Get<int32_t>();
    LocalTensor<int32_t> tokenI = workI;
    LocalTensor<int32_t> corrI = workI[sortNum_];
    LocalTensor<float> workF = keysBuffer_.Get<float>();

    // floor(f / k) via an fp32 reciprocal plus one residual correction. Every
    // intermediate is an integer < 2^24, hence fp32-exact, BUT the whole
    // construction is only valid for k a power of two - see the analysis below.
    //
    // Exactness boundary (do not widen without fixing this): token0 = floor(f *
    // fl(1/k)). For 280 of the k reachable at nk <= 4096 (41, 47, 55, 61, 82, ...;
    // 568 of all k in [1, 4096]) fl(1/k) < 1/k, so k * fl(1/k) < 1 and the
    // residual correction
    // corr = floor((f - token0*k) * fl(1/k)) saturates at 0 exactly when it is
    // needed most: f = m*k decodes to token0 = m-1, res = k, corr = 0, i.e. the
    // token is one low. kMajor then becomes k*n + m - 1 >= nk, stepping outside
    // the bijection sort #2 assumes, and expandedRowIdx is silently mis-mapped
    // (all values stay in range, so nothing faults).
    // For k = 2^j, fl(1/k) is exact, f * fl(1/k) and res * fl(1/k) are exact, so
    // corr == 0 always and token == f/k exactly. The kernel entry therefore
    // keeps non-power-of-two k on the legacy path (integer div/mod, exact for
    // any k) instead of running this chain.
    // tests/unit/test_moe_sort_histogram_equivalence.cpp models this exact op
    // sequence, proves the boundary over k in [1, 4096], and cross-checks the
    // full output contract for the gated geometries.
    Cast(fF, dstToSrc, RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, fF, invK_, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(tokenI, workF, RoundMode::CAST_FLOOR, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(workF, tokenI, RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, workF, kF_, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Sub(workF, fF, workF, nk_);            // res = f - token*k, in (-k, 2k)
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, workF, invK_, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(corrI, workF, RoundMode::CAST_FLOOR, nk_);  // corr in {-1, 0, 1}
    AscendC::PipeBarrier<PIPE_V>();
    Add(tokenI, tokenI, corrI, nk_);       // token = f / k exactly
    AscendC::PipeBarrier<PIPE_V>();

    // kMajor = (f - token*k) * n + token, kept in fp32 (exact, < 2^24) and
    // negated for the descending Sort<float, true>. Scalar Mul is broadcast as
    // Muls on fp32 because this CANN has no scalar int Mul overload.
    Cast(workF, tokenI, RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, workF, kF_, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Sub(workF, fF, workF, nk_);            // kslot = f - token*k
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, workF, nF_, nk_);          // kslot*n
    AscendC::PipeBarrier<PIPE_V>();
    Cast(fF, tokenI, RoundMode::CAST_ROUND, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    Add(workF, workF, fF, nk_);            // + token
    AscendC::PipeBarrier<PIPE_V>();
    Muls(workF, workF, (float)-1, nk_);
    AscendC::PipeBarrier<PIPE_V>();
    if (sortNum_ > nk_) {
        Duplicate(workF[nk_], MIN_FP32, sortNum_ - nk_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Sort-2 payload = arange (dst positions), regenerated over the scratch.
    ArithProgression<int32_t>(inLocal[sortNum_], 0, 1, sortNum_);
    sortInQueue_.EnQue(inLocal);
}

__aicore__ inline void MoeSortHistogram::WalkAndWrite(LocalTensor<float> outLocal)
{
    LocalTensor<int32_t> sortedIds = outLocal[0].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> dstToSrc = outLocal[sortNum_].ReinterpretCast<int32_t>();

    // Segment 0/1: bulk copies of the sort-1 result.
    DataCopyParams sliceParams;
    sliceParams.blockCount = 1;
    sliceParams.blockLen = nk_ * sizeof(int32_t);
    AscendC::PipeBarrier<PIPE_ALL>();
    DataCopyPad(seg0Gm_, sortedIds, sliceParams);
    DataCopyPad(seg1Gm_, dstToSrc, sliceParams);
    AscendC::PipeBarrier<PIPE_ALL>();

    // cumsum[e] = upper_bound(sortedIds, e) via one monotonic pass; the active
    // experts are exactly where the bound moves. O(nk + E) scalar UB steps,
    // versus the legacy nk-iteration div/mod loop plus a second 3E-step scan.
    // The gate pins expertStart == 0, so loop index and expert id coincide.
    LocalTensor<int64_t> cumsumStage = cumsumStageBuf_.Get<int64_t>();
    LocalTensor<int32_t> activeStage = activeStageBuf_.Get<int32_t>();
    if (vecCumsum_) {
        LocalTensor<int32_t> scratch = cumsumScratchBuf_.Get<int32_t>();
        MoeSortVecWalk(sortedIds, nk_, expertNum_, scratch, cumsumStage, activeStage,
                       vecV1_, vecV2_, vecV3_);
    } else {
        // Scalar fallback: one monotonic pass over the sorted ids. This is the
        // measured hot spot of the fast path (~83% of its runtime at nk=512) and
        // is what MoeSortVecWalk() replaces.
        int32_t p = 0;
        int32_t prev = 0;
        int32_t activeCount = 0;
        for (int64_t e = 0; e < expertNum_; ++e) {
            while (p < static_cast<int32_t>(nk_) && sortedIds.GetValue(p) <= static_cast<int32_t>(e)) {
                ++p;
            }
            cumsumStage.SetValue(e, static_cast<int64_t>(p));
            if (p > prev) {
                activeStage.SetValue(1 + activeCount, static_cast<int32_t>(e));
                ++activeCount;
            }
            prev = p;
        }
        activeStage.SetValue(0, activeCount);
    }

    event_t eventSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventSToMte3);
    WaitFlag<HardEvent::S_MTE3>(eventSToMte3);
    DataCopyExtParams cumsumCopy{static_cast<uint16_t>(1),
        static_cast<uint32_t>(expertNum_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(cumsumGm_, cumsumStage, cumsumCopy);
    AscendC::PipeBarrier<PIPE_ALL>();

    // MTE3 must release the output buffer before sort-2 reuses the queue.
    event_t eventMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    sortOutQueue_.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortHistogram::SortByKMajor()
{
    // Input queue holds [kMajor keys | arange payload]; keysBuffer_ the fp32 keys.
    LocalTensor<int32_t> inLocal = sortInQueue_.DeQue<int32_t>();
    LocalTensor<float> keysFp32 = keysBuffer_.Get<float>();
    LocalTensor<uint32_t> payloadU32 = inLocal[sortNum_].ReinterpretCast<uint32_t>();

    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer_.Get<float>(GetSortLen<float>(sortNum_));
    Concat(concatLocal, keysFp32, tempTensor, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> sortedLocal = sortedBuffer_.Get<float>(GetSortLen<float>(sortNum_));
    Sort<float, true>(sortedLocal, concatLocal, payloadU32, tempTensor, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> outLocal = sortOutQueue_.AllocTensor<float>();
    LocalTensor<float> sortedKeys = outLocal[0];
    LocalTensor<uint32_t> sortedPayload = outLocal[sortNum_].ReinterpretCast<uint32_t>();
    Extract(sortedKeys, sortedPayload, sortedLocal, sortRepeat_);
    AscendC::PipeBarrier<PIPE_V>();
    // sortedPayload[j] = dst of the element with kMajor == j, i.e. expandedRowIdx[j].
    sortOutQueue_.EnQue<float>(outLocal);
    sortInQueue_.FreeTensor(inLocal);
}

__aicore__ inline void MoeSortHistogram::FinalWrites()
{
    LocalTensor<float> outLocal = sortOutQueue_.DeQue<float>();
    LocalTensor<int32_t> expandedRowIdx = outLocal[sortNum_].ReinterpretCast<int32_t>();

    DataCopyParams sliceParams;
    sliceParams.blockCount = 1;
    sliceParams.blockLen = nk_ * sizeof(int32_t);
    DataCopyPad(expandedRowIdxGm_, expandedRowIdx, sliceParams);
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<int32_t> activeStage = activeStageBuf_.Get<int32_t>();
    const int32_t activeCount = activeStage.GetValue(0);
    DataCopyExtParams activeCopy{static_cast<uint16_t>(1),
        static_cast<uint32_t>((activeCount + 1) * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(activeExpertsGm_, activeStage, activeCopy);
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<int32_t> scalarStage = scalarStageBuf_.Get<int32_t>();
    scalarStage.SetValue(0, static_cast<int32_t>(nk_));
    // The scalar store above must be visible to the MTE3 copy that reads it, and
    // the PipeBarrier below only drains AFTER the copy has already been issued.
    // The legacy path relies on a PipeBarrier<PIPE_ALL> between the SetValue and
    // the copy (moe_expert_tokens_count.h), and the cumsum write above uses the
    // same S->MTE3 event pair, so take it explicitly here too: expertTotalCount
    // drives init_routing_v3's perCoreRow/needCoreNum, so a stale UB word would
    // mis-tile the downstream gather.
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyExtParams totalCopy{static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(totalCountGm_, scalarStage, totalCopy);
    AscendC::PipeBarrier<PIPE_ALL>();

    sortOutQueue_.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortHistogram::Process()
{
    CopyIn();
    LocalTensor<float> sort1Out = SortByExpert();
    ComputeKMajor(sort1Out);
    WalkAndWrite(sort1Out);
    SortByKMajor();
    FinalWrites();
}

} // namespace MoeSortExpertIdxAndTokenCount
#endif // MOE_SORT_HISTOGRAM_H
