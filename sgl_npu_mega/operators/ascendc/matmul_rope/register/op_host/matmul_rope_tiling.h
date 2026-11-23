#ifndef MEGAKERNEL_MATMUL_ROPE_TILING_H
#define MEGAKERNEL_MATMUL_ROPE_TILING_H

namespace matmulRope {
struct MatmulRopeTilingData {
    uint32_t bs;
    uint32_t numHead;
    uint32_t matmulN;
    uint32_t matmulK;
    uint32_t ropeK;
    uint32_t tBs;
    uint32_t tNumHead;
    uint32_t tMatmulN;
};
}  // namespace matmulRope

#endif // MEGAKERNEL_MATMUL_ROPE_TILING_H
