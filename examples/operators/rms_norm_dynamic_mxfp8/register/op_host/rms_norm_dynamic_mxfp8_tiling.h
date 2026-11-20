#ifndef MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_TILING_H
#define MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_TILING_H

namespace rmsNormDynamicMxQuant{
struct RmsNormDynamicMxfp8TilingData {
    uint32_t row;
    uint32_t col;
    uint32_t rowTile;
    uint32_t colTile;
    float epsilon;
    float reciprocal;
};
}  // namespace rmsNormDynamicMxQuant

#endif // MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_TILING_H
