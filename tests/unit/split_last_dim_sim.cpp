// Run the production entry points with checked byte DMA and event credits.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>

#define __aicore__
#define __gm__
#define __global__

namespace AscendC {
constexpr unsigned capacity = 128 * 24896 * 2;
alignas(32) uint8_t src[capacity], dst[4][capacity], ub[16384];
uint8_t owners[4][capacity / 32];
unsigned lane;

enum class TPosition { VECCALC };
enum class HardEvent { MTE2_MTE3, MTE3_MTE2 };
enum Event { EVENT_ID0, EVENT_ID1 };
bool pending[2][2];

template<HardEvent E> void SetFlag(Event e) { assert(!pending[int(E)][e]); pending[int(E)][e] = true; }
template<HardEvent E> void WaitFlag(Event e) { assert(pending[int(E)][e]); pending[int(E)][e] = false; }

template<class T> struct GlobalTensor {
    T *ptr;
    unsigned size;
    void SetGlobalBuffer(T *p, unsigned n) { ptr = p; size = n; }
    GlobalTensor operator[](unsigned i) const { assert(i < size); return {ptr + i, size - i}; }
};
template<TPosition P> struct TBuf {
    template<class T> GlobalTensor<T> Get() { return {ub, sizeof(ub)}; }
};
struct TPipe {
    void InitBuffer(TBuf<TPosition::VECCALC> &, unsigned size) { assert(size == sizeof(ub)); }
    void Destroy() { for (auto &bank : pending) for (bool flag : bank) assert(!flag); }
};

struct DataCopyExtParams { unsigned count, len, a, b, c; };
template<class T> struct DataCopyPadExtParams { bool enabled; unsigned a, b, c; };
using Bytes = GlobalTensor<uint8_t>;

void DataCopyPad(Bytes to, Bytes from, DataCopyExtParams p, DataCopyPadExtParams<uint8_t> = {})
{
    assert(p.count == 1 && p.len <= to.size && p.len <= from.size);
    auto address = uintptr_t(to.ptr);
    if (address >= uintptr_t(dst) && address < uintptr_t(dst) + sizeof(dst)) {
        unsigned offset = address - uintptr_t(dst);
        for (unsigned i = offset / 32; i <= (offset + p.len - 1) / 32; ++i) {
            auto &owner = owners[i / (capacity / 32)][i % (capacity / 32)];
            assert(owner == 0 || owner == lane + 1);
            owner = lane + 1;
        }
    }
    std::memcpy(to.ptr, from.ptr, p.len);
}

void DataCopy(Bytes to, Bytes from, unsigned len)
{
    assert(!((uintptr_t(to.ptr) | uintptr_t(from.ptr) | len) & 31));
    DataCopyPad(to, from, {1, len, 0, 0, 0});
}
}  // namespace AscendC

#include "split2_last_dim.cpp"
#include "split3_last_dim.cpp"
#include "split4_last_dim.cpp"

int main()
{
    using namespace AscendC;
    const unsigned shapes[][4] = {{128,128}, {1536,512}, {1024,1024,1024}, {2048,2048,2048},
        {4096,4096,4096}, {8192,8192,8192}, {3072,8,128,128}, {6144,16,128,128},
        {12288,32,128,128}, {24576,64,128,128}, {8,32}, {16,64}, {8,128,24,128}, {8,8,8,8}};
    for (unsigned i = 0; i < capacity; ++i) src[i] = uint8_t((i * 2654435761u) >> 24);
    uint64_t io[] = {uintptr_t(src), uintptr_t(dst[0]), uintptr_t(dst[1]), uintptr_t(dst[2]), uintptr_t(dst[3])};
    for (const auto &shape : shapes) {
        for (unsigned rows : {1, 2, 3, 6, 8, 12, 24, 48, 95, 96, 127, 128}) {
            mk::operators::SplitTiling t{rows, 0, {}, 1};
            unsigned n = 0;
            for (unsigned width : shape) {
                if (!width) break;
                if (width % 16) t.rowUnit = 2;
                t.widths[n++] = 2 * width;
                t.rowBytes += 2 * width;
            }
            auto run = n == 2 ? split2_last_dim_impl_v2 : n == 3 ? split3_last_dim_impl_v2 : split4_last_dim_impl_v2;
            for (unsigned blocks : {1, 4, 11, 21, 56, 64, 72}) {
                std::memset(owners, 0, sizeof(owners));
                for (unsigned i = 0; i < n; ++i) std::memset(dst[i], 0xff, rows * t.widths[i]);
                for (lane = 0; lane < blocks; ++lane) run(io, (const uint8_t *)&t, lane, blocks);
                if (shape[0] == 3072 && shape[1] == 8) {
                    const unsigned jobs = 3 * rows + (rows + 1) / 2;
                    const unsigned active = jobs < blocks ? jobs : blocks;
                    for (unsigned r = 0; r < rows; ++r) {
                        assert(owners[0][r * t.widths[0] / 32] == 1 + r % active);
                        assert(owners[1][r / 2] == 1 + (rows + r / 2) % active);
                    }
                    for (unsigned r = 0; r < rows; ++r) {
                        assert(owners[2][r * 8] == 1 + (rows + (rows + 1) / 2 + r) % active);
                        assert(owners[3][r * 8] == 1 + (2 * rows + (rows + 1) / 2 + r) % active);
                    }
                }
                for (unsigned r = 0; r < rows; ++r) {
                    unsigned offset = r * t.rowBytes;
                    for (unsigned i = 0; i < n; ++i) {
                        assert(std::memcmp(dst[i] + r * t.widths[i], src + offset, t.widths[i]) == 0);
                        offset += t.widths[i];
                    }
                }
            }
        }
    }
}
