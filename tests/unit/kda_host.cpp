// Execute the production kernel on CPU. This models the subset of C310
// instructions used here, not the device reduction tree or DMA latency.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define __ubuf__
#define __gm__
#define __aicore__
#define __simd_callee__
#define __simd_vf__
using bfloat16_t = uint16_t;
using half = uint16_t;

namespace AscendC {
alignas(256) unsigned char ub[155904];
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_V, MTE2_MTE3, V_MTE3, MTE3_V };
enum { EVENT_ID0, EVENT_ID1, PIPE_ALL, PIPE_V };
bool flags[4][2];
template <HardEvent e> void SetFlag(int id) { assert(!flags[int(e)][id]); flags[int(e)][id] = true; }
template <HardEvent e> void WaitFlag(int id) { assert(flags[int(e)][id]); flags[int(e)][id] = false; }
template <int p> void PipeBarrier() {
    if (p == PIPE_ALL) for (auto &pair : flags) for (bool f : pair) assert(!f);
}

template <typename T> struct GlobalTensor {
    T *p;
    void SetGlobalBuffer(T *addr) { p = addr; }
    T GetValue(uint64_t i) const { return p[i]; }
    GlobalTensor operator[](uint64_t i) const { return {p + i}; }
};
template <typename T> struct LocalTensor {
    T *p;
    uint32_t count;
    LocalTensor(TPosition, uint32_t off, uint32_t n) : p(reinterpret_cast<T *>(ub + off)), count(n) {
        assert(off + n * sizeof(T) <= sizeof(ub));
    }
    T *GetPhyAddr() { return p; }
    template <typename U> LocalTensor<U> ReinterpretCast() {
        return {TPosition::VECCALC, uint32_t(reinterpret_cast<unsigned char *>(p) - ub), uint32_t(count*sizeof(T)/sizeof(U))};
    }
    LocalTensor operator[](uint32_t i) const {
        assert(i < count);
        auto tail = *this;
        tail.p += i;
        tail.count -= i;
        return tail;
    }
};
struct DataCopyParams { uint16_t rows, len, srcGap, dstGap; };
template <typename Dst, typename Src> void DataCopy(Dst dst, Src src, DataCopyParams c) {
    const auto bytes = 32 * c.len;
    for (int i = 0; i < c.rows; ++i)
        std::memcpy(reinterpret_cast<char *>(dst.p) + i * (bytes + 32*c.dstGap),
                    reinterpret_cast<char *>(src.p) + i * (bytes + 32*c.srcGap), bytes);
}
template <typename Dst, typename Src> void DataCopy(Dst dst, Src src, uint32_t count) {
    assert((count * sizeof(*src.p)) % 32 == 0);
    std::memcpy(dst.p, src.p, count * sizeof(*src.p));
}
template <typename T> void Duplicate(LocalTensor<T> dst, T value, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.p[i] = value;
}

namespace MicroAPI {
enum class RegLayout { ZERO, ONE };
enum class SatMode { SAT, NO_SAT };
enum class MaskMergeMode { ZEROING, MERGING };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class MaskPattern { ALL, VL1 };
enum class LoadDist { DIST_DINTLV_B32, DIST_BRC_B16, DIST_BRC_B32 };
enum class StoreDist { DIST_INTLV_B32 };
struct CastTrait { RegLayout lane; SatMode sat; MaskMergeMode merge; RoundMode mode; };
struct UnalignRegForStore {};
using MaskReg = int;
template <typename T, MaskPattern p> int CreateMask() { return p == MaskPattern::ALL ? 256/sizeof(T) : 1; }
template <typename T> struct RegTensor { T v[256/sizeof(T)]; };
using Vec = RegTensor<float>;
template <typename T> void LoadAlign(RegTensor<T> &r, T *p) { std::memcpy(r.v, p, 256); }
template <typename T, LoadDist dist> void LoadAlign(RegTensor<T> &r, T *p) { for (auto &v : r.v) v = *p; }
template <typename T, LoadDist dist> void LoadAlign(Vec &x, Vec &y, T *p) {
    for (int i = 0; i < 64; ++i) { x.v[i] = p[2*i]; y.v[i] = p[2*i+1]; }
}
template <typename T, StoreDist dist> void StoreAlign(T *p, Vec &x, Vec &y, int n) {
    for (int i = 0; i < n; ++i) { p[2*i] = x.v[i]; p[2*i+1] = y.v[i]; }
}
template <typename T> void StoreAlign(T *p, RegTensor<T> &v, int n) { std::memcpy(p, v.v, n*sizeof(T)); }
template <typename T> void StoreUnAlign(T *&p, RegTensor<T> &v, UnalignRegForStore &, int) { *p++ = v.v[0]; }
template <typename T> void StoreUnAlignPost(T *, UnalignRegForStore &, int) {}
template <typename Dst, typename Src, const CastTrait &trait>
void Cast(RegTensor<Dst> &d, RegTensor<Src> &s, int mask) {
    for (int i = 0; i < 64 && i < mask; ++i) {
        const int j = 2*i + int(trait.lane);
        if constexpr (std::is_same<Dst, float>::value) {
            uint32_t bits = uint32_t(s.v[j]) << 16;
            std::memcpy(&d.v[i], &bits, 4);
        } else {
            uint32_t bits;
            std::memcpy(&bits, &s.v[i], 4);
            d.v[j] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        }
    }
}
#define EACH for (int i = 0; i < n; ++i)
void Duplicate(Vec &d, float x, int n) { EACH d.v[i] = x; }
void Duplicate(Vec &d, Vec &x, int n) { Duplicate(d, x.v[0], n); }
void Mul(Vec &d, Vec &x, Vec &y, int n) { EACH d.v[i] = x.v[i]*y.v[i]; }
void Add(Vec &d, Vec &x, Vec &y, int n) { EACH d.v[i] = x.v[i]+y.v[i]; }
void Sub(Vec &d, Vec &x, Vec &y, int n) { EACH d.v[i] = x.v[i]-y.v[i]; }
void Div(Vec &d, Vec &x, Vec &y, int n) { EACH d.v[i] = x.v[i]/y.v[i]; }
void Muls(Vec &d, Vec &x, float y, int n) { EACH d.v[i] = x.v[i]*y; }
void Adds(Vec &d, Vec &x, float y, int n) { EACH d.v[i] = x.v[i]+y; }
void Exp(Vec &d, Vec &x, int n) { EACH d.v[i] = std::exp(x.v[i]); }
void Sqrt(Vec &d, Vec &x, int n) { EACH d.v[i] = std::sqrt(x.v[i]); }
void MulAddDst(Vec &d, Vec &x, Vec &y, int n) { EACH d.v[i] = std::fma(x.v[i], y.v[i], d.v[i]); }
void ReduceSum(Vec &d, Vec &x, int n) {
    // A serial 64-term float sum can move a projection across a BF16
    // midpoint. Use a balanced FP32 reduction for the host approximation.
    Vec partial = x;
    assert(n == 64);
    for (int width = n / 2; width > 0; width /= 2) {
        for (int i = 0; i < width; ++i) partial.v[i] += partial.v[i + width];
    }
    d.v[0] = partial.v[0];
}
#undef EACH
}  // namespace MicroAPI
}  // namespace AscendC

#include "kda_chain.h"

static_assert(mk::operators::kdaChainBlocks(1) == 8);
static_assert(mk::operators::kdaChainBlocks(2) == 16);
static_assert(mk::operators::kdaChainBlocks(4) == 32);
static_assert(mk::operators::kdaChainBlocks(6) == 48);
static_assert(mk::operators::kdaChainBlocks(8) == 64);
static_assert(mk::operators::kdaChainBlocks(16) == 64);

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void simulate(uint64_t *args, mk::operators::KdaChainTiling *tiling) {
    const auto blocks = mk::operators::kdaChainBlocks(tiling->batch);
    for (uint16_t lane = 0; lane < blocks; ++lane) {
        if (tiling->betaFp32) mk::operators::kda::Run<float>(args, tiling, lane, blocks);
        else mk::operators::kda::Run<bfloat16_t>(args, tiling, lane, blocks);
    }
}

extern "C" EXPORT void simulate_direct(uint64_t *args, mk::operators::KdaChainDirectTiling *tiling) {
    const auto blocks = mk::operators::kdaChainBlocks(tiling->chain.batch);
    for (uint16_t lane = 0; lane < blocks; ++lane) {
        if (tiling->chain.betaFp32) {
            mk::operators::kda::Run<float, true>(args, &tiling->chain, lane, blocks, tiling->temporalSlots);
        } else {
            mk::operators::kda::Run<bfloat16_t, true>(args, &tiling->chain, lane, blocks, tiling->temporalSlots);
        }
    }
}
