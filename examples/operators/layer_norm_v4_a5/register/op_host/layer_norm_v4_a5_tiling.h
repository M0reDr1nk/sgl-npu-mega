#ifndef MEGAKERNEL_LAYER_NORM_V4_A5_TILING_H_
#define MEGAKERNEL_LAYER_NORM_V4_A5_TILING_H_

#include <cstdint>

enum LayerNormV4A5DType : uint32_t {
    LNV4_A5_FP16 = 0,
    LNV4_A5_FLOAT = 1,
    LNV4_A5_BF16 = 2,
};

#pragma pack(push, 1)
struct LayerNormV4A5TilingData {
    int64_t a = 0;
    int64_t aBlockFactor = 0;
    int32_t aUbFactor = 0;
    int32_t aUbFactorAlignB32 = 0;
    int32_t r = 0;
    int32_t rAlign = 0;
    int32_t formerBlockUbLoops = 0;
    int32_t tailBlockUbLoops = 0;
    int32_t powerOfTwoForR = 0;
    float epsilon = 0.0f;
    int8_t nullptrGamma = 0;
    int8_t nullptrBeta = 0;
    uint16_t reserved = 0;
    uint32_t tilingKey = 0;
};
#pragma pack(pop)

using LayerNormV4TilingDataRegBaseTwoPassPerf = LayerNormV4A5TilingData;
static_assert(sizeof(LayerNormV4A5TilingData) == 56, "unexpected LayerNormV4 A5 tiling ABI");

#ifndef __CCE_AICORE__
#include <algorithm>

template <typename T>
inline T LayerNormV4A5CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

inline uint32_t LayerNormV4A5Key(uint32_t xDtype, uint32_t paramDtype)
{
    // 支持的组合：
    // x=F32, param=F32 -> 500
    // x=F32, param=BF16 -> 502
    // x=FP16, param=F32 -> 510
    // x=FP16, param=FP16 -> 511
    // x=FP16, param=BF16 -> 512
    // x=BF16, param=F32 -> 520
    // x=BF16, param=BF16 -> 522
    if (xDtype == LNV4_A5_FLOAT && paramDtype == LNV4_A5_FLOAT) return 500;
    if (xDtype == LNV4_A5_FLOAT && paramDtype == LNV4_A5_BF16) return 502;
    if (xDtype == LNV4_A5_FP16 && paramDtype == LNV4_A5_FLOAT) return 510;
    if (xDtype == LNV4_A5_FP16 && paramDtype == LNV4_A5_FP16) return 511;
    if (xDtype == LNV4_A5_FP16 && paramDtype == LNV4_A5_BF16) return 512;
    if (xDtype == LNV4_A5_BF16 && paramDtype == LNV4_A5_FLOAT) return 520;
    if (xDtype == LNV4_A5_BF16 && paramDtype == LNV4_A5_BF16) return 522;
    return 0;
}

inline bool MakeLayerNormV4A5Tiling(
    uint32_t numRow, uint32_t numCol, float epsilon,
    uint32_t xDtype, uint32_t gammaDtype, uint32_t betaDtype,
    bool gammaNull, bool betaNull, LayerNormV4A5TilingData& tiling)
{
    constexpr int64_t kCoreNum = 24;
    constexpr int64_t kUbSize = 248 * 1024;
    constexpr int64_t kBlockSize = 32;
    constexpr int64_t kVlFp32 = 64;
    constexpr int64_t kRowThreshold = 4096;
    constexpr int64_t kColThreshold = 8192;

    if (numRow == 0 || numCol == 0) return false;
    
    // 确定参数数据类型
    uint32_t paramDtype = gammaNull ? (betaNull ? xDtype : betaDtype) : gammaDtype;
    if ((!gammaNull && gammaDtype != paramDtype) || (!betaNull && betaDtype != paramDtype)) {
        return false;
    }
    
    uint32_t key = LayerNormV4A5Key(xDtype, paramDtype);
    if (key == 0) return false;

    int64_t xElemSize = xDtype == LNV4_A5_FLOAT ? 4 : 2;
    int64_t paramElemSize = paramDtype == LNV4_A5_FLOAT ? 4 : 2;
    int64_t elemAlign = kBlockSize / xElemSize;
    int64_t rAlign = LayerNormV4A5CeilDiv<int64_t>(numCol, elemAlign) * elemAlign;
    
    if (rAlign > 4 * kVlFp32 * kVlFp32 ||
        (numRow >= kRowThreshold && rAlign >= kColThreshold)) {
        return false;
    }

    int64_t ubCanUseSize = kUbSize - kVlFp32 * static_cast<int64_t>(sizeof(float)) * 4;
    int64_t rowWeight = 2 * paramElemSize + 4 * xElemSize + sizeof(float);
    
    auto canFit = [&](int64_t curA) {
        int64_t curAAlign = LayerNormV4A5CeilDiv<int64_t>(curA, 8) * 8;
        return curA * rAlign * rowWeight <= ubCanUseSize - 4 * curAAlign;
    };
    
    if (!canFit(1)) return false;

    int64_t aBlockFactor = LayerNormV4A5CeilDiv<int64_t>(numRow, kCoreNum);
    int64_t blockNum = LayerNormV4A5CeilDiv<int64_t>(numRow, aBlockFactor);
    int64_t aUbFactor = std::min<int64_t>(ubCanUseSize / (rAlign * rowWeight), aBlockFactor);
    
    while (aUbFactor > 0 && !canFit(aUbFactor)) --aUbFactor;
    if (aUbFactor == 0) return false;

    tiling.a = numRow;
    tiling.aBlockFactor = aBlockFactor;
    tiling.aUbFactor = static_cast<int32_t>(aUbFactor);
    tiling.aUbFactorAlignB32 = static_cast<int32_t>(LayerNormV4A5CeilDiv<int64_t>(aUbFactor, 8) * 8);
    tiling.r = static_cast<int32_t>(numCol);
    tiling.rAlign = static_cast<int32_t>(rAlign);
    tiling.formerBlockUbLoops = static_cast<int32_t>(LayerNormV4A5CeilDiv<int64_t>(aBlockFactor, aUbFactor));
    int64_t tailBlockRows = numRow - aBlockFactor * (blockNum - 1);
    tiling.tailBlockUbLoops = static_cast<int32_t>(LayerNormV4A5CeilDiv<int64_t>(tailBlockRows, aUbFactor));
    int64_t powerOfTwoForR = 1;
    while (powerOfTwoForR < numCol) powerOfTwoForR *= 2;
    tiling.powerOfTwoForR = static_cast<int32_t>(powerOfTwoForR);
    tiling.epsilon = epsilon;
    tiling.nullptrGamma = gammaNull ? 1 : 0;
    tiling.nullptrBeta = betaNull ? 1 : 0;
    tiling.tilingKey = key;
    return true;
}
#endif

#endif