#ifndef MEGAKERNEL_RMS_NORM_ROPE_SCATTER_TILING_H
#define MEGAKERNEL_RMS_NORM_ROPE_SCATTER_TILING_H

namespace rmsNormRope {
struct RmsNormRopeSctterTilingData {
    uint32_t row;
    uint32_t rmsNormHeadSize;
    uint32_t ropeHeadSize;
    uint32_t rowTile;
    float epsilon;
    float reciprocal;
};
}  // namespace rmsNormRope

#endif // MEGAKERNEL_RMS_NORM_ROPE_SCATTER_TILING_H
