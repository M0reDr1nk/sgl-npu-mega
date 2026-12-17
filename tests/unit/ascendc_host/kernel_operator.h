#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

#define __gm__
#define __aicore__
using GM_ADDR = uint8_t *;

// Model the DMA, local buffers, and event pairs used by the production headers.
namespace AscendC {
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_S, S_MTE3, V_S, MTE2_MTE3, MTE3_MTE2 };
enum { PIPE_ALL };
enum { EVENT_ID0, EVENT_ID1 };
inline bool pending[5][2]{};
alignas(32) inline uint8_t ub[240 * 1024];

template <HardEvent event> void SetFlag(int id)
{
    assert(!pending[int(event)][id]);
    pending[int(event)][id] = true;
}
template <HardEvent event> void WaitFlag(int id)
{
    assert(pending[int(event)][id]);
    pending[int(event)][id] = false;
}
template <int pipe> void PipeBarrier()
{
    for (auto &pair : pending) {
        for (bool flag : pair) assert(!flag);
    }
}

template <typename T> struct GlobalTensor {
    T *ptr{};
    void SetGlobalBuffer(T *addr, uint64_t = 0) { ptr = addr; }
    GlobalTensor operator[](uint64_t offset) const { return {ptr + offset}; }
};

template <typename T> struct LocalTensor {
    T *ptr;
    uint32_t size;
    LocalTensor(TPosition, uint32_t offset, uint32_t n) : ptr(reinterpret_cast<T *>(ub + offset)), size(n)
    {
        assert(offset + n * sizeof(T) <= sizeof(ub));
    }
    LocalTensor operator[](uint32_t offset) const
    {
        assert(offset < size);
        return {TPosition::VECCALC, uint32_t(reinterpret_cast<const uint8_t *>(ptr + offset) - ub), size - offset};
    }
    template <typename U> LocalTensor<U> ReinterpretCast() const
    {
        return {TPosition::VECCALC, uint32_t(reinterpret_cast<const uint8_t *>(ptr) - ub), uint32_t(size * sizeof(T) / sizeof(U))};
    }
    T GetValue(uint32_t i) const { assert(i < size); return ptr[i]; }
    void SetValue(uint32_t i, T value) { assert(i < size); ptr[i] = value; }
};

template <TPosition position> struct TBuf {
    uint32_t offset, bytes;
    template <typename T> LocalTensor<T> Get() { return {position, offset, uint32_t(bytes / sizeof(T))}; }
};

struct TPipe {
    uint32_t used = 0;
    template <TPosition position> void InitBuffer(TBuf<position> &buffer, uint32_t bytes)
    {
        assert(used + bytes <= sizeof(ub));
        buffer = {used, bytes};
        used += bytes;
    }
    void Destroy() { PipeBarrier<PIPE_ALL>(); }
};

struct DataCopyExtParams { uint16_t count; uint32_t blockLen, srcStride, dstStride, reserved; };
template <typename T> struct DataCopyPadExtParams { bool enabled; uint8_t left, right; T value; };

template <typename Dst, typename Src> void DataCopy(Dst dst, Src src, uint32_t count)
{
    const auto bytes = count * sizeof(*dst.ptr);
    assert(bytes % 32 == 0);
    std::memcpy(dst.ptr, src.ptr, bytes);
}
template <typename T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams params)
{
    assert(params.count == 1 && params.blockLen <= src.size * sizeof(T));
    std::memcpy(dst.ptr, src.ptr, params.blockLen);
}
template <typename T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams params,
                                       DataCopyPadExtParams<T>)
{
    assert(params.count == 1 && params.blockLen <= dst.size * sizeof(T));
    std::memcpy(dst.ptr, src.ptr, params.blockLen);
}
template <typename T> void Duplicate(LocalTensor<T> dst, T value, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) dst.SetValue(i, value);
}
}  // namespace AscendC
