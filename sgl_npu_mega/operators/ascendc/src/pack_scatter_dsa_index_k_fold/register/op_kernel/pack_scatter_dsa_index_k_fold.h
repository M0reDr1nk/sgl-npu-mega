/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Fused DSA indexer key-side Hadamard rotation, per-token FP8 quantization and
 * index_k / index_k_scale scatter.
 *
 * Replaces the F.linear + npu_dynamic_quant pair that precedes the index_k cache
 * writes in DSAIndexer with one vector kernel: BF16 rotated_k rows come in, the
 * normalized 128x128 Hadamard rotation and the symmetric per-token FP8 e4m3
 * quantization happen in registers, and the FP8 payload plus the FP32 scale are
 * scattered into the two caches exactly like pack_scatter_dsa_index_k.
 */
#ifndef PACK_SCATTER_DSA_INDEX_K_FOLD_H
#define PACK_SCATTER_DSA_INDEX_K_FOLD_H

#include "kernel_operator.h"
#include "../op_host/pack_scatter_dsa_index_k_fold_tiling.h"

using namespace AscendC;
using namespace AscendC::MicroAPI;
using namespace mk::operators;

namespace {

using BF = bfloat16_t;
using F = RegTensor<float>;
using FP8 = fp8_e4m3fn_t;

constexpr uint32_t kRowElems = 128;
// dav-c310 has 64 FP32 lanes, so a 128-element row is two registers.
constexpr uint32_t kHalfElems = 64;

// F.linear's weight is the BF16 rounding of 1/sqrt(128): 0.08838834764831845
// has an 8-bit mantissa in BF16, so the effective multiplier is 0.08837890625.
// Using the FP32 constant instead would shift every rotated value.
constexpr float kHadamardScale = 0.08837890625f;

// FP8 e4m3 max magnitude, so scale = amax / 448. The exact scale formula and
// rounding of torch_npu.npu_dynamic_quant are still being characterized on
// device; this is the single place to correct once they land.
constexpr float kFp8E4M3Amax = 448.0f;
// npu_dynamic_quant derives its scale by multiplying with the reciprocal
// constant: a device characterization showed amax * (1/448) reproduces the
// operator's scale bit for bit, while amax / 448 does not.
constexpr float kInvFp8E4M3Amax = 1.0f / 448.0f;

constexpr CastTrait kCastEven = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait kCastOdd = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait kPackOdd = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kPackEven = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};
constexpr CastTrait kPackFp8 = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void LoadBf16Row(F &even, F &odd, __ubuf__ BF *src, MaskReg &bf16Full)
{
    RegTensor<BF> packed;
    LoadAlign(packed, src);
    Cast<float, BF, kCastEven>(even, packed, bf16Full);
    Cast<float, BF, kCastOdd>(odd, packed, bf16Full);
}

// One radix-2 butterfly over a 128-lane window held as two 64-lane registers.
// In the current layout the butterfly pairs lanes that DINTLV splits into the
// even and odd halves, so a single Add/Sub pair covers the whole stage.
__simd_callee__ inline void ButterflyStage(__ubuf__ float *dst, __ubuf__ float *src, MaskReg &mask)
{
    F even, odd, sum, diff;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
    Add(sum, even, odd, mask);
    Sub(diff, even, odd, mask);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, sum, diff, mask);
}

__simd_callee__ inline void Deinterleave(__ubuf__ float *dst, __ubuf__ float *src, MaskReg &mask)
{
    F even, odd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
    StoreAlign(dst, even, mask);
    StoreAlign(dst + kHalfElems, odd, mask);
}

__simd_callee__ inline void Interleave(__ubuf__ float *dst, __ubuf__ float *src, MaskReg &mask)
{
    F lo, hi;
    LoadAlign(lo, src);
    LoadAlign(hi, src + kHalfElems);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, lo, hi, mask);
}

// Unnormalized 128-point Walsh-Hadamard transform, equal to the Sylvester
// Hadamard matrix product. The stride-2^k butterfly pairs lanes that become
// adjacent once the row is laid out as 2^k interleaved sub-sequences, so each
// stage is one DINTLV/INTLV pair and the layout is walked by de-interleaving on
// the way in and interleaving on the way out. Six layout steps in each direction
// leave the result back in bufA. Only DINTLV/INTLV loads and stores are used, so
// no predicate patterns, gathers or per-launch coefficient tables are needed.
__simd_callee__ inline void FastHadamard128(__ubuf__ float *bufA, __ubuf__ float *bufB, MaskReg &mask)
{
    __ubuf__ float *cur = bufA;
    __ubuf__ float *nxt = bufB;
    for (uint32_t stage = 0; stage < 6; ++stage) {
        ButterflyStage(cur, cur, mask);
        Deinterleave(nxt, cur, mask);
        __ubuf__ float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    ButterflyStage(cur, cur, mask);
    for (uint32_t stage = 0; stage < 6; ++stage) {
        Interleave(nxt, cur, mask);
        __ubuf__ float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
}

// Rotate one BF16 row, quantize it to FP8 e4m3 and leave the 128-byte payload in
// kPtr plus the FP32 scale in scalePtr.
__simd_vf__ inline void QuantizeRow(
    __ubuf__ BF *inPtr, __ubuf__ float *bufA, __ubuf__ float *bufB,
    __ubuf__ FP8 *kPtr, __ubuf__ float *scalePtr, uint32_t fold)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg bf16Full = CreateMask<half, MaskPattern::ALL>();
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    MaskReg fp8Half = CreateMask<FP8, MaskPattern::VL64>();

    F v0, v1;
    LoadBf16Row(v0, v1, inPtr, bf16Full);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(bufA, v0, v1, mask);

    if (fold != 0) {
        FastHadamard128(bufA, bufB, mask);
        LoadAlign(v0, bufA);
        LoadAlign(v1, bufA + kHalfElems);
        Muls(v0, v0, kHadamardScale, mask);
        Muls(v1, v1, kHadamardScale, mask);
        // F.linear returns BF16 and npu_dynamic_quant consumes BF16, so
        // round-trip through BF16 before measuring the row abs-max.
        RegTensor<BF> packed;
        Cast<BF, float, kPackOdd>(packed, v1, mask);
        Cast<BF, float, kPackEven>(packed, v0, mask);
        Cast<float, BF, kCastEven>(v0, packed, bf16Full);
        Cast<float, BF, kCastOdd>(v1, packed, bf16Full);
    } else {
        LoadAlign(v0, bufA);
        LoadAlign(v1, bufA + kHalfElems);
    }

    F a0, a1, rowMax, amax, one, scale, rscale;
    Abs(a0, v0, mask);
    Abs(a1, v1, mask);
    Max(rowMax, a0, a1, mask);
    ReduceMax(amax, rowMax, mask);
    Muls(scale, amax, kInvFp8E4M3Amax, first);
    Duplicate(one, 1.0f, first);
    Div(rscale, one, scale, first);
    StoreAlign(scalePtr, scale, first);
    Duplicate(rscale, rscale, mask);

    Mul(v0, v0, rscale, mask);
    Mul(v1, v1, rscale, mask);
    RegTensor<FP8> q0, q1;
    Cast<FP8, float, kPackFp8>(q0, v0, mask);
    Cast<FP8, float, kPackFp8>(q1, v1, mask);
    StoreAlign(kPtr, q0, fp8Half);
    StoreAlign(kPtr + kHalfElems, q1, fp8Half);
}

}  // namespace

class KernelPackScatterDsaIndexKFold {
public:
    __aicore__ inline void Init(
        GM_ADDR k, GM_ADDR slotMapping,
        GM_ADDR kCache, GM_ADDR scaleCache,
        const __gm__ PackScatterDsaIndexKFoldTilingData *tiling,
        uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        numSlots = tiling->numSlots;
        kBytes = tiling->kBytes;
        scaleBytes = tiling->scaleBytes;
        slotIsI64 = tiling->slotIsI64;
        fold = tiling->fold;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        const uint64_t slotElemBytes = slotIsI64 ? sizeof(int64_t) : sizeof(int32_t);
        const uint64_t kInBytes = static_cast<uint64_t>(kRowElems) * sizeof(BF);
        kGm.SetGlobalBuffer((__gm__ uint8_t *)k, static_cast<uint64_t>(rows) * kInBytes);
        slotBytesGm.SetGlobalBuffer((__gm__ uint8_t *)slotMapping,
            static_cast<uint64_t>(rows) * slotElemBytes);
        kCacheGm.SetGlobalBuffer((__gm__ uint8_t *)kCache,
            static_cast<uint64_t>(numSlots) * kBytes);
        scaleCacheGm.SetGlobalBuffer((__gm__ uint8_t *)scaleCache,
            static_cast<uint64_t>(numSlots) * scaleBytes);

        pipe.InitBuffer(slotsBuf, AlignUp(rows * static_cast<uint32_t>(slotElemBytes)));
        pipe.InitBuffer(inBuf, AlignUp(kRowElems * static_cast<uint32_t>(sizeof(BF))));
        pipe.InitBuffer(bufA, AlignUp(kRowElems * static_cast<uint32_t>(sizeof(float))));
        pipe.InitBuffer(bufB, AlignUp(kRowElems * static_cast<uint32_t>(sizeof(float))));
        pipe.InitBuffer(kBuf, AlignUp(kBytes));
        pipe.InitBuffer(scaleBuf, AlignUp(scaleBytes));
    }

    __aicore__ inline void Process()
    {
        if (rows == 0 || blockIdx >= rows) {
            pipe.Destroy();
            return;
        }

        const uint32_t slotElemBytes = slotIsI64 ? 8u : 4u;
        auto localSlotBytes = slotsBuf.Get<uint8_t>();
        const DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(localSlotBytes, slotBytesGm,
                    DataCopyExtParams{1, rows * slotElemBytes, 0, 0, 0}, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        auto localSlots64 = slotsBuf.Get<int64_t>();
        auto localSlots32 = slotsBuf.Get<int32_t>();
        auto localInBytes = inBuf.Get<uint8_t>();
        auto localK = kBuf.Get<uint8_t>();
        auto localScale = scaleBuf.Get<uint8_t>();
        __ubuf__ BF *inPtr = (__ubuf__ BF *)localInBytes.GetPhyAddr();
        __ubuf__ float *bufAPtr = (__ubuf__ float *)bufA.Get<float>().GetPhyAddr();
        __ubuf__ float *bufBPtr = (__ubuf__ float *)bufB.Get<float>().GetPhyAddr();
        __ubuf__ FP8 *kPtr = (__ubuf__ FP8 *)localK.GetPhyAddr();
        __ubuf__ float *scalePtr = (__ubuf__ float *)localScale.GetPhyAddr();

        const DataCopyExtParams kLoadParams{1, kRowElems * static_cast<uint32_t>(sizeof(BF)), 0, 0, 0};
        const DataCopyExtParams kStoreParams{1, kBytes, 0, 0, 0};
        const DataCopyExtParams scaleStoreParams{1, scaleBytes, 0, 0, 0};

        for (uint32_t row = blockIdx; row < rows; row += blockDim) {
            const int64_t slot = slotIsI64 ? localSlots64.GetValue(row)
                                           : static_cast<int64_t>(localSlots32.GetValue(row));
            if (slot < 0 || static_cast<uint64_t>(slot) >= static_cast<uint64_t>(numSlots)) {
                continue;
            }
            // Resolve duplicate slots in input order, even across lanes: the
            // largest row index wins so no two lanes write the same slot.
            bool lastWriter = true;
            for (uint32_t next = row + 1; next < rows; ++next) {
                const int64_t nextSlot =
                    slotIsI64 ? localSlots64.GetValue(next)
                              : static_cast<int64_t>(localSlots32.GetValue(next));
                if (nextSlot == slot) {
                    lastWriter = false;
                    break;
                }
            }
            if (!lastWriter) {
                continue;
            }

            DataCopyPad(localInBytes, kGm[static_cast<uint64_t>(row) * kRowElems * sizeof(BF)],
                        kLoadParams, padParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            QuantizeRow(inPtr, bufAPtr, bufBPtr, kPtr, scalePtr, fold);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(kCacheGm[static_cast<uint64_t>(slot) * kBytes], localK, kStoreParams);
            // 4B scales are unaligned; DataCopyPad writes only the row bytes.
            DataCopyPad(scaleCacheGm[static_cast<uint64_t>(slot) * scaleBytes],
                        localScale, scaleStoreParams);

            if (row + blockDim < rows) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kPackScatterDsaIndexKFoldDmaAlign - 1u) &
               ~(kPackScatterDsaIndexKFoldDmaAlign - 1u);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> slotsBuf;
    TBuf<TPosition::VECCALC> inBuf;
    TBuf<TPosition::VECCALC> bufA;
    TBuf<TPosition::VECCALC> bufB;
    TBuf<TPosition::VECCALC> kBuf;
    TBuf<TPosition::VECCALC> scaleBuf;

    GlobalTensor<uint8_t> kGm;
    GlobalTensor<uint8_t> slotBytesGm;
    GlobalTensor<uint8_t> kCacheGm;
    GlobalTensor<uint8_t> scaleCacheGm;

    uint32_t rows;
    uint32_t numSlots;
    uint32_t kBytes;
    uint32_t scaleBytes;
    uint32_t slotIsI64;
    uint32_t fold;
    uint32_t blockIdx;
    uint32_t blockDim;
};

#endif  // PACK_SCATTER_DSA_INDEX_K_FOLD_H
