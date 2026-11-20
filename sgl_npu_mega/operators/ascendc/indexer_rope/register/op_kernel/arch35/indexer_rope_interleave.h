#pragma once

#include "kernel_operator.h"

namespace indexer_rope_kernel::arch35 {
using namespace AscendC;

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kRopePairs = 32;

constexpr Reg::CastTrait kCastBf16ToFp32 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr Reg::CastTrait kCastFp32ToBf16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// GLM-5.2 sets indexer_rope_interleave=True.  This is the fixed-shape A5
// specialization of ops-transformer arch35 InterleaveModeVF:
//   out[2i]     = x[2i]     * cos[i] - x[2i + 1] * sin[i]
//   out[2i + 1] = x[2i + 1] * cos[i] + x[2i]     * sin[i]
// The compact cache row is [cos(32), sin(32)], and x[64:128] is NoPE.
__aicore__ inline void InterleaveModeVF(
    const LocalTensor<bfloat16_t> &x,
    const LocalTensor<bfloat16_t> &compactCosSin,
    const LocalTensor<bfloat16_t> &y)
{
    __local_mem__ bfloat16_t *xUb =
        reinterpret_cast<__local_mem__ bfloat16_t *>(x.GetPhyAddr());
    __local_mem__ bfloat16_t *cacheUb =
        reinterpret_cast<__local_mem__ bfloat16_t *>(compactCosSin.GetPhyAddr());
    __local_mem__ bfloat16_t *yUb =
        reinterpret_cast<__local_mem__ bfloat16_t *>(y.GetPhyAddr());

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> ropeBf16;
        MicroAPI::RegTensor<bfloat16_t> noPeBf16;
        MicroAPI::RegTensor<bfloat16_t> cosBf16;
        MicroAPI::RegTensor<bfloat16_t> sinBf16;
        MicroAPI::RegTensor<bfloat16_t> ropeOutBf16;
        MicroAPI::RegTensor<bfloat16_t> noPeOutBf16;
        MicroAPI::RegTensor<float> rope;
        MicroAPI::RegTensor<float> noPe;
        MicroAPI::RegTensor<float> even;
        MicroAPI::RegTensor<float> odd;
        MicroAPI::RegTensor<float> cos;
        MicroAPI::RegTensor<float> sin;
        MicroAPI::RegTensor<float> outEven;
        MicroAPI::RegTensor<float> outOdd;
        MicroAPI::RegTensor<float> rotated;
        MicroAPI::RegTensor<float> interleaveUnused;
        MicroAPI::RegTensor<float> tmp;

        uint32_t fullCount = kRopeDim;
        MicroAPI::MaskReg fullMask = MicroAPI::UpdateMask<float>(fullCount);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            ropeBf16, xUb);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            noPeBf16, xUb + kRopeDim);
        MicroAPI::Cast<float, bfloat16_t, kCastBf16ToFp32>(
            rope, ropeBf16, fullMask);
        MicroAPI::Cast<float, bfloat16_t, kCastBf16ToFp32>(
            noPe, noPeBf16, fullMask);

        // arch35 DeInterleave consumes two vector registers.  The first 32
        // lanes of even/odd come from the 64-value RoPE prefix; lanes sourced
        // from noPe are masked out of the rotary arithmetic.
        MicroAPI::DeInterleave<float>(even, odd, rope, noPe);

        uint32_t pairCount = kRopePairs;
        MicroAPI::MaskReg pairMask = MicroAPI::UpdateMask<float>(pairCount);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            cosBf16, cacheUb);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            sinBf16, cacheUb + kRopePairs);
        MicroAPI::Cast<float, bfloat16_t, kCastBf16ToFp32>(
            cos, cosBf16, pairMask);
        MicroAPI::Cast<float, bfloat16_t, kCastBf16ToFp32>(
            sin, sinBf16, pairMask);

        MicroAPI::Mul(outEven, even, cos, pairMask);
        MicroAPI::Mul(tmp, odd, sin, pairMask);
        MicroAPI::Sub(outEven, outEven, tmp, pairMask);
        MicroAPI::Mul(outOdd, odd, cos, pairMask);
        MicroAPI::Mul(tmp, even, sin, pairMask);
        MicroAPI::Add(outOdd, outOdd, tmp, pairMask);

        MicroAPI::Interleave<float>(
            rotated, interleaveUnused, outEven, outOdd);
        MicroAPI::Cast<bfloat16_t, float, kCastFp32ToBf16>(
            ropeOutBf16, rotated, fullMask);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(
            yUb, ropeOutBf16, fullMask);

        // BF16 -> FP32 -> BF16 is exact for finite model activations.
        MicroAPI::Cast<bfloat16_t, float, kCastFp32ToBf16>(
            noPeOutBf16, noPe, fullMask);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(
            yUb + kRopeDim, noPeOutBf16, fullMask);
    }
}

} // namespace indexer_rope_kernel::arch35
