#ifndef MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_COMMON_H
#define MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_COMMON_H

#include "kernel_operator.h"

using namespace AscendC;

namespace rmsNormDynamicMxQuant {
using FP8E4M3 = fp8_e4m3fn_t;
using FP8E8M0 = fp8_e8m0_t;
constexpr uint32_t FP8_E4M3_BLOCK_SIZE = 32;

struct RmsNormParam {
    float reciprocal;
    float epsilon;
    uint32_t row;
    uint32_t col;
    float scale;
    uint16_t isScaleEnable;
};
}  // namespace rmsNormDynamicMxQuant
#endif // MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_COMMON_H
