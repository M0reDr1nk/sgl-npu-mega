#pragma once

#include <type_traits>
#include "../op_host/kda_conv_recurrent_onorm_tiling.h"
#include "kda_vector.h"

namespace mk::operators::kda {
constexpr uint32_t HEADS = 8;
constexpr uint32_t PLANE = HEADS * D;
constexpr uint32_t CHANNELS = 3 * PLANE;
constexpr uint32_t MATRIX = D * D;
constexpr uint32_t ROW = D * sizeof(BF);

// Explicit UB byte offsets, all 256-byte aligned. No TPipe allocations.
constexpr uint32_t RAW = 2 * MATRIX * sizeof(float);      // 131072: two FP32 state banks
constexpr uint32_t WEIGHTS = RAW + 3 * (W + 3) * ROW;     // 139520: raw history + input
constexpr uint32_t QKV = WEIGHTS + 3 * 4 * ROW;           // 142592: four taps
constexpr uint32_t GATE = QKV + 3 * W * ROW;              // 148736: BF16 convolution
constexpr uint32_t G = GATE + W * ROW;                    // 150784: decay input
constexpr uint32_t OUT = G + W * ROW;                     // 152832: output gate
constexpr uint32_t NORM = OUT + W * ROW;                  // 154880: recurrence / norm output
constexpr uint32_t BIAS = NORM + ROW;                     // 155136: RMS weight
constexpr uint32_t BETA = BIAS + D * sizeof(float);       // 155648: dt_bias
constexpr uint32_t UB_BYTES = BETA + W * HEADS * sizeof(float);
static_assert(UB_BYTES == 155904 && UB_BYTES <= 220 * 1024, "KDA UB budget");

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ const uint64_t *args, uint32_t index)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer((__gm__ T *)args[index]);
    return tensor;
}

template <typename T>
__aicore__ inline LocalTensor<T> Local(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

template <typename T>
__aicore__ inline __ubuf__ T *Ptr(LocalTensor<T> x)
{
    return (__ubuf__ T *)x.GetPhyAddr();
}

__aicore__ inline DataCopyParams Rows(uint16_t count, uint32_t stride, bool store)
{
    const uint16_t gap = (stride - D) * sizeof(BF) / 32;
    return DataCopyParams{count, ROW / 32, uint16_t(store ? 0 : gap), uint16_t(store ? gap : 0)};
}

template <typename Beta, bool Direct = false>
__aicore__ inline void Run(__gm__ const uint64_t *args, const __gm__ KdaChainTiling *tiling,
                           uint16_t lane, uint16_t lanes, uint32_t temporalSlots = 0)
{
    const uint32_t width = tiling->width;
    auto x = Global<BF>(args, 0);
    auto betaIn = Global<Beta>(args, 1);
    auto gateIn = Global<BF>(args, 2);
    auto gIn = Global<BF>(args, 3);
    auto taps = Global<BF>(args, 4);
    auto normIn = Global<BF>(args, 5);
    auto aLog = Global<float>(args, 6);
    auto dtBias = Global<float>(args, 7);
    auto slots = Global<int64_t>(args, 8);
    auto accepted = Global<int32_t>(args, 9);
    auto bounds = Global<int32_t>(args, 10);
    auto indices = Global<int32_t>(args, 11);
    auto invalid = Global<uint8_t>(args, 12);
    auto conv = Global<BF>(args, 13);
    auto state = Global<float>(args, 14);
    auto initial = state;
    auto sourceSlots = slots;
    if constexpr (Direct) {
        initial = Global<float>(args, 15);
        sourceSlots = Global<int64_t>(args, 16);
    }
    const uint32_t output = Direct ? 17 : 15;
    auto normed = Global<BF>(args, output);
    auto convRef = Global<BF>(args, output + 1);
    auto stateRef = Global<float>(args, output + 2);

    auto banks = Local<float>(0, 2 * MATRIX);
    auto raw = Local<BF>(RAW, 3 * (W + 3) * D);
    auto weights = Local<BF>(WEIGHTS, 12 * D);
    auto qkv = Local<BF>(QKV, 3 * W * D);
    auto gate = Local<BF>(GATE, W * D);
    auto g = Local<BF>(G, W * D);
    auto out = Local<BF>(OUT, W * D);
    auto norm = Local<BF>(NORM, D);
    auto bias = Local<float>(BIAS, D);
    auto beta = Local<Beta>(BETA, W * HEADS);

    for (uint32_t task = lane; task < tiling->batch * HEADS; task += lanes) {
        const uint32_t b = task / HEADS, h = task % HEADS, token = b * width;
        const int64_t slot = slots.GetValue(b);
        const uint64_t base = uint64_t(token) * PLANE + h * D;
        // Interior padding can share one free scratch slot. No lane may mutate it.
        bool valid = !invalid.GetValue(b) && slot >= 0 && slot < tiling->convSlots &&
                     bounds.GetValue(b) == int32_t(token) && bounds.GetValue(b + 1) == int32_t(token + width);
        uint64_t offsets[W];
        for (uint32_t t = 0; valid && t < width; ++t) {
            const uint32_t index = indices.GetValue(token + t);
            valid = index < tiling->stateSlots;
            offsets[t] = (uint64_t(index) * HEADS + h) * MATRIX;
        }
        uint64_t initialOffset = 0;
        if (valid) {
            if constexpr (Direct) {
                const int64_t source = sourceSlots.GetValue(b);
                valid = source >= 0 && source < temporalSlots;
                if (valid) {
                    initialOffset = (uint64_t(source) * HEADS + h) * MATRIX;
                }
            } else {
                initialOffset = offsets[0];
            }
        }
        if (valid) {
            const int32_t count = accepted.GetValue(b);
            const uint32_t start = count <= 1 ? 0 : (uint32_t(count) > width ? width - 1 : count - 1);
            const uint64_t history = uint64_t(slot) * (width + 2) * CHANNELS + h * D;
            // Direct Verify reads the committed state without staging a scratch snapshot.
            DataCopy(banks, initial[initialOffset], MATRIX);
            for (uint32_t p = 0; p < 3; ++p) {
                const uint32_t ch = p * PLANE + h * D, pos = p * (W + 3) * D;
                DataCopy(raw[pos], conv[history + start * CHANNELS + p * PLANE], Rows(3, CHANNELS, false));
                DataCopy(raw[pos + 3 * D], x[token * CHANNELS + ch], Rows(width, CHANNELS, false));
                DataCopy(weights[p * 4 * D], taps[ch], Rows(4, CHANNELS, false));
            }
            DataCopy(gate, gateIn[base], Rows(width, PLANE, false));
            DataCopy(g, gIn[base], Rows(width, PLANE, false));
            DataCopy(norm, normIn, D);
            DataCopy(bias, dtBias[h * D], D);
            DataCopy(beta, betaIn[token * HEADS], width * HEADS);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t p = 0; p < 3; ++p) {
                // Discard row zero, keep two old rows and append raw BF16 projections.
                DataCopy(convRef[history + p * PLANE], raw[(p * (W + 3) + 1) * D], Rows(width + 2, CHANNELS, true));
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Convolve(Ptr(raw), Ptr(weights), Ptr(qkv), width);
            const float logA = aLog.GetValue(h);
            for (uint32_t t = 0; t < width; ++t) {
                const uint32_t src = (t & 1) * MATRIX, dst = MATRIX - src;
                // MTE3 and V may read the same bank concurrently. Fence only
                // before overwriting the bank whose DMA started two steps ago.
                const auto event = (t & 1) ? EVENT_ID1 : EVENT_ID0;
                if (t >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(event);
                }
                PipeBarrier<PIPE_V>();
                Step<Beta>(Ptr(banks[dst]), Ptr(banks[src]), Ptr(qkv[t * D]), Ptr(gate[t * D]),
                           Ptr(beta[t * HEADS + h]), Ptr(bias), logA, Ptr(out[t * D]));
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(stateRef[offsets[t]], banks[dst], MATRIX);
                if (t + 2 < width) {
                    SetFlag<HardEvent::MTE3_V>(event);
                }
            }
            PipeBarrier<PIPE_V>();
            GatedNorm(Ptr(out), Ptr(g), Ptr(norm), width);
        } else {
            Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), width * D);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(normed[base], out, Rows(width, PLANE, true));
        PipeBarrier<PIPE_ALL>();  // Drain this lane before reusing its UB for another request.
    }
}
}  // namespace mk::operators::kda
