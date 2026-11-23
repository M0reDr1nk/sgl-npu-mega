#ifndef MEGAKERNEL_RMS_NORM_ROPE_SCATTER_COMMON_H
#define MEGAKERNEL_RMS_NORM_ROPE_SCATTER_COMMON_H

#include "kernel_operator.h"

using namespace AscendC;

namespace rmsNormRope {
constexpr uint8_t ALIGN_BLOCK_SIZE = 32; // 32B对齐
using FP8E4M3 = fp8_e4m3fn_t;
struct RmsNormScatterParam {
    // rms_norm
    float reciprocal;
    float epsilon;
    uint32_t row;
    uint32_t rowStride;
    uint32_t col;
    float scale;
    uint16_t isScaleEnable;
    // scatter
    uint32_t dTileSize;
    uint64_t scaleOffset;
};

struct PerTileQuantParams {
    uint32_t row;
    uint32_t col;
    uint32_t tileSize;
};

struct RopeScatterParams {
    uint32_t row;
    uint32_t rowStride;
    uint32_t col;
    uint32_t dTileSize;
};
}  // namespace rmsNormRope
#endif // MEGAKERNEL_RMS_NORM_ROPE_SCATTER_COMMON_H
