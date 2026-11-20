#ifndef MEGAKERNEL_MATMUL_ROPE_COMMON_H
#define MEGAKERNEL_MATMUL_ROPE_COMMON_H

#include "kernel_operator.h"

using namespace AscendC;

namespace matmulRope {
template <typename T>
__aicore__ inline T CeilDivT(T num1, T num2)
{
    if (num2 == 0) {
        return static_cast<T>(0);
    }
    return (num1 + num2 - 1) / num2;
}
template <typename T>
__aicore__ inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}
constexpr uint8_t ALIGN_BLOCK_SIZE = 32; // 32B对齐
constexpr uint32_t BLOCK_CUBE_SIZE = 16; // L1上m轴16对齐
constexpr uint32_t SHIFTS_UNIT = 4;
constexpr uint32_t ROUND_UP_UNIT = 15;       // for round up
// mte2 <> mte1
#define A_EVENT0 EVENT_ID4
#define A_EVENT1 EVENT_ID5
#define B_EVENT0 EVENT_ID6
#define B_EVENT1 EVENT_ID7

// m <> mte1
#define L0A_EVENT0 EVENT_ID3
#define L0A_EVENT1 EVENT_ID4
#define L0B_EVENT0 EVENT_ID5
#define L0B_EVENT1 EVENT_ID6

// fix <> m
#define L0C_EVENT0 EVENT_ID3
#define L0C_EVENT1 EVENT_ID4
constexpr int FINISH_VEC = 0x6;
constexpr int SYNC_MODE_CUBE_VEC = 0x3;
constexpr uint32_t L1_A_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L1_B_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L0A_PP_SIZE = 32 * 1024;
constexpr uint32_t L0B_PP_SIZE = 32 * 1024;
constexpr uint32_t L0C_PP_SIZE = 64 * 1024;
constexpr uint32_t UB_SIZE = 32 * 1024;
struct Rectangle {
    uint32_t row;
    uint32_t col;
    uint32_t stride;
};

struct RopeScatterParams {
    uint32_t bs;
    uint32_t row;
    uint32_t col;
    uint32_t rowStride;
    uint32_t rowOutStride;
    uint32_t tokenInStride;
    uint32_t tokenOutStride;
};

struct MMParams {
    uint32_t bs;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepK;
    uint32_t kL1StepSize;
    uint32_t stepM;
    uint32_t mInStride;
    uint32_t mOutStride;
    uint32_t tokenInStride;
    uint32_t tokenOutStride;
    uint32_t tokenInStrideContinue;
    // Per-token row stride of the *cast* workSpace (bf16, rope stripped, heads
    // of this tile packed contiguously).  CastX writes each token as m*k
    // contiguous elements, so the matmul A-matrix (read from workSpace) must be
    // indexed with this stride — NOT tokenInStrideContinue, which is the stride
    // of the original float X layout (numHead * matmulK) and only coincides
    // when a tile covers every head (tNumHead == numHead).
    uint32_t wsTokenStride;
};

struct MMBufParams {
    uint32_t aL1BufIter = 0;
    uint32_t bL1BufIter = 0;
    TBuffAddr aL1BufAddr;
    TBuffAddr bL1BufAddr;
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    TBuffAddr aL0BufAddr;
    TBuffAddr bL0BufAddr;
    TBuffAddr cL0BufAddr;
};
}  // namespace matmulRope
#endif // MEGAKERNEL_MATMUL_ROPE_COMMON_H
