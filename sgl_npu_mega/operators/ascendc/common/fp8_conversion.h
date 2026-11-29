/**
 * Shared FP8_E4M3FN utility.
 *
 * Provides constants (both sides) and CPU-side fp32-to-fp8 converter.
 * Device side gets fp8_e4m3fn_t from kernel_operator.h directly.
 */
#pragma once

#include <cstdint>

namespace fp8 {

// ---- Constants (available on both device and CPU) -------------------------
constexpr float FP8_E4M3_MAX_VALUE = 448.0f;
constexpr float FP8_E4M3_MIN_VALUE = -448.0f;

// ---- CPU-side FP32 to FP8_E4M3FN converter --------------------------------
// Define FP8_CONVERSION_HOST before including this header to enable.
#ifdef FP8_CONVERSION_HOST

union Fp32Bits {
    float f;
    uint32_t u;
};

inline uint8_t cpu_fp32_to_fp8_e4m3(float val) {
    Fp32Bits fb;
    fb.f = val;

    // NaN / Inf -> positive NaN
    if ((fb.u & 0x7F800000) == 0x7F800000)
        return 0x7F;

    uint32_t sign = (fb.u >> 31) & 1;

    // Clamp to representable range
    if (val >= FP8_E4M3_MAX_VALUE)
        return sign ? 0xFE : 0x7E;
    if (val <= FP8_E4M3_MIN_VALUE)
        return sign ? 0xFE : 0x00;

    // Zero
    if (fb.u == 0 || fb.u == 0x80000000)
        return sign ? 0x80 : 0x00;

    float absVal = sign ? -val : val;
    Fp32Bits absBits;
    absBits.f = absVal;

    int32_t unbiasedExp = static_cast<int32_t>((absBits.u >> 23) & 0xFF) - 127;
    uint32_t mant = absBits.u & 0x7FFFFF;

    // Below half of the smallest E4M3 subnormal (2^-10) -> flush to zero.
    // unbiasedExp == -10 is still above the rounding threshold and must be
    // rounded through the subnormal path (2^-10 ties to +0 under RNE).
    if (unbiasedExp < -10)
        return sign ? 0x80 : 0x00;

    int32_t fp8Exp;
    uint32_t fp8Mant;

    if (unbiasedExp < -6) {
        // Subnormal: stored_exp = 0, value = 2^(-6) * mant/8
        fp8Exp = 0;
        int32_t rightShift = 14 - unbiasedExp;
        uint32_t fullMant = 0x800000 | mant;
        fp8Mant = (fullMant >> rightShift) & 0x7;
        uint32_t roundBit = (fullMant >> (rightShift - 1)) & 1;
        uint32_t sticky = (fullMant & ((1u << (rightShift - 1)) - 1)) != 0 ? 1 : 0;
        if (roundBit && (sticky || (fp8Mant & 1))) {
            fp8Mant++;
            if (fp8Mant > 7) {
                fp8Mant = 0;
                fp8Exp = 1;
            }
        }
    } else {
        // Normal
        fp8Exp = unbiasedExp + 7;
        uint32_t shiftAmt = 23 - 3;
        fp8Mant = (mant >> shiftAmt) & 0x7;
        uint32_t roundBit = (mant >> (shiftAmt - 1)) & 1;
        uint32_t sticky = (mant & ((1u << (shiftAmt - 1)) - 1)) != 0 ? 1 : 0;
        if (roundBit && (sticky || (fp8Mant & 1))) {
            fp8Mant++;
            if (fp8Mant > 7) {
                fp8Mant = 0;
                fp8Exp++;
            }
        }
        if (fp8Exp > 15)
            return sign ? 0xFF : 0x7F;
        if (fp8Exp == 15 && fp8Mant > 6)
            fp8Mant = 6;
    }

    return static_cast<uint8_t>((sign << 7) | (fp8Exp << 3) | fp8Mant);
}

// FP8_E4M3FN to FP32 decoder (for roundtrip verification)
inline float fp8_e4m3_to_float(uint8_t fp8) {
    uint32_t sign = (fp8 >> 7) & 1;
    uint32_t exp = (fp8 >> 3) & 0xF;
    uint32_t mant = fp8 & 0x7;

    if (exp == 0) {
        // Subnormal or zero
        if (mant == 0)
            return sign ? -0.0f : 0.0f;
        float v = static_cast<float>(mant) / 8.0f / 64.0f; // * 2^(-6)
        return sign ? -v : v;
    }
    if (exp == 15 && mant == 7) {
        // NaN (only 0x7F / 0xFF)
        uint32_t bits = 0x7FC00000 | (sign << 31);
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }
    // Normal: exp range 1-15, mant 0-6 for exp=15 (max=448.0)
    // Use std::ldexp to avoid UB from negative shift
    float v = (1.0f + static_cast<float>(mant) / 8.0f);
    v = std::ldexp(v, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}

#endif // FP8_CONVERSION_HOST

} // namespace fp8
