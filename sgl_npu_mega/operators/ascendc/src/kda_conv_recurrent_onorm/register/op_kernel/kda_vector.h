#pragma once

// dav-c310 has 64 FP32 lanes. Even/odd pairs keep the CANN V-first reduction
// order (even product, odd FMA, then one reduction over 64 lanes).
namespace mk::operators::kda {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using BF = bfloat16_t;
using F = RegTensor<float>;
constexpr uint32_t D = 128;
constexpr uint32_t W = 8;
constexpr CastTrait EVEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait ODD = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait PACK_ODD = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait PACK_EVEN = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};

__simd_callee__ inline void LoadBF(F &a, F &b, __ubuf__ BF *src, MaskReg &full)
{
    RegTensor<BF> data;
    LoadAlign(data, src);
    Cast<float, BF, EVEN>(a, data, full);
    Cast<float, BF, ODD>(b, data, full);
}

__simd_callee__ inline void SaveBF(__ubuf__ BF *dst, F &a, F &b, MaskReg &mask, MaskReg &full)
{
    RegTensor<BF> data;
    Cast<BF, float, PACK_ODD>(data, b, mask);
    Cast<BF, float, PACK_EVEN>(data, a, mask);
    StoreAlign(dst, data, full);
}

__simd_callee__ inline void Logistic(F &y, F &x, MaskReg &mask)
{
    F one;
    Muls(y, x, -1.0f, mask);
    Exp(y, y, mask);
    Adds(y, y, 1.0f, mask);
    Duplicate(one, 1.0f, mask);
    Div(y, one, y, mask);
}

__simd_vf__ inline void Convolve(__ubuf__ BF *raw, __ubuf__ BF *weights, __ubuf__ BF *out, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    for (uint16_t plane = 0; plane < 3; ++plane) {
        for (uint16_t t = 0; t < width; ++t) {
            F a, b, x, y, u, v;
            Duplicate(a, 0.0f, mask);
            Duplicate(b, 0.0f, mask);
#pragma unroll 4
            for (uint16_t tap = 0; tap < 4; ++tap) {
                LoadBF(x, y, raw + (plane * (W + 3) + t + tap) * D, full);
                LoadBF(u, v, weights + (plane * 4 + tap) * D, full);
                MulAddDst(a, x, u, mask);
                MulAddDst(b, y, v, mask);
            }
            Logistic(x, a, mask);
            Logistic(y, b, mask);
            Mul(a, a, x, mask);
            Mul(b, b, y, mask);
            SaveBF(out + (plane * W + t) * D, a, b, mask, full);
        }
    }
}

__simd_callee__ inline void Dot(F &out, F &a, F &b, F &x, F &y, MaskReg &mask)
{
    F sum;
    Mul(sum, a, x, mask);
    MulAddDst(sum, b, y, mask);
    ReduceSum(out, sum, mask);
}

template <bool RMS>
__simd_callee__ inline void Normalize(F &a, F &b, MaskReg &mask)
{
    F norm, one;
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    Dot(norm, a, b, a, b, mask);
    if constexpr (RMS) {
        Muls(norm, norm, 1.0f / D, first);
    }
    // Native KDA Verify uses rsqrt(sum(x*x) + 1e-12) for 128-wide Q/K.
    // The output gate uses the checkpoint RMS epsilon on the mean square.
    Adds(norm, norm, RMS ? 1.0e-5f : 1.0e-12f, first);
    Sqrt(norm, norm, first);
    Duplicate(one, 1.0f, mask);
    Div(norm, one, norm, first);
    Duplicate(norm, norm, mask);
    Mul(a, a, norm, mask);
    Mul(b, b, norm, mask);
}

__simd_callee__ inline void Decay(F &gate, F &bias, F &expA, MaskReg &mask)
{
    Add(gate, gate, bias, mask);
    Mul(gate, gate, expA, mask);
    Logistic(gate, gate, mask);
    Muls(gate, gate, -5.0f, mask);
    Exp(gate, gate, mask);
}

template <typename Beta>
__simd_vf__ inline void Step(__ubuf__ float *dst, __ubuf__ float *src, __ubuf__ BF *qkv,
                             __ubuf__ BF *gate, __ubuf__ Beta *betaIn, __ubuf__ float *bias,
                             float aLog, __ubuf__ BF *out)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    F q0, q1, k0, k1, d0, d1, b0, b1, expA, beta, dk0, dk1;
    LoadBF(q0, q1, qkv, full);
    LoadBF(k0, k1, qkv + W * D, full);
    Normalize<false>(q0, q1, mask);
    Normalize<false>(k0, k1, mask);
    Muls(q0, q0, 0.08838834764831845f, mask);
    Muls(q1, q1, 0.08838834764831845f, mask);
    LoadBF(d0, d1, gate, full);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bias);
    Duplicate(expA, aLog, mask);
    Exp(expA, expA, mask);
    Decay(d0, b0, expA, mask);
    Decay(d1, b1, expA, mask);
    if constexpr (std::is_same<Beta, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaIn);
    } else {
        RegTensor<BF> packed;
        LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, betaIn);
        Cast<float, BF, EVEN>(beta, packed, full);
    }
    Logistic(beta, beta, mask);
    Mul(dk0, d0, k0, mask);
    Mul(dk1, d1, k1, mask);
    Mul(k0, k0, beta, mask);
    Mul(k1, k1, beta, mask);

    // Each V row is independent. Keep it live across prediction and update
    // instead of rereading the source bank or materializing residuals in UB.
    UnalignRegForStore store;
    __ubuf__ BF *cursor = out;
#pragma unroll 1
    for (uint16_t r = 0; r < D; ++r) {
        F s0, s1, prediction, value, result;
        RegTensor<BF> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, src + r * D);
        Dot(prediction, s0, s1, dk0, dk1, mask);
        LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, qkv + 2 * W * D + r);
        Cast<float, BF, EVEN>(value, packed, full);
        Duplicate(prediction, prediction, mask);
        Sub(value, value, prediction, mask);
        Mul(s0, s0, d0, mask);
        Mul(s1, s1, d1, mask);
        MulAddDst(s0, value, k0, mask);
        MulAddDst(s1, value, k1, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + r * D, s0, s1, mask);
        Dot(result, s0, s1, q0, q1, mask);
        Cast<BF, float, PACK_EVEN>(packed, result, first);
        StoreUnAlign(cursor, packed, store, 1);
    }
    StoreUnAlignPost(cursor, store, 0);
}

__simd_vf__ inline void GatedNorm(__ubuf__ BF *out, __ubuf__ BF *g, __ubuf__ BF *norm, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    F w0, w1;
    LoadBF(w0, w1, norm, full);
    for (uint16_t t = 0; t < width; ++t) {
        F a, b, x, y;
        LoadBF(a, b, out + t * D, full);
        LoadBF(x, y, g + t * D, full);
        Normalize<true>(a, b, mask);
        Logistic(x, x, mask);
        Logistic(y, y, mask);
        Mul(a, a, w0, mask);
        Mul(b, b, w1, mask);
        Mul(a, a, x, mask);
        Mul(b, b, y, mask);
        SaveBF(out + t * D, a, b, mask, full);
    }
}
}  // namespace mk::operators::kda
