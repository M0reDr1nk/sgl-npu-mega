#include "kernel_operator.h"

struct PkNativeSystemArgs;

namespace {

constexpr uint32_t kPositions = ROUTE_ROWS * ROUTE_TOPK;
constexpr uint32_t kScaleBytes = ROUTE_WIDTH / 32;
constexpr uint32_t kKeysBytes = kPositions * sizeof(int32_t);
constexpr uint32_t kGroupTile = 4;
static_assert(ROUTE_WIDTH % 1024 == 0 && kKeysBytes % 32 == 0);
static_assert(ROUTE_EXPERTS % kGroupTile == 0);

template <typename T>
__aicore__ inline __gm__ T *address(const __gm__ uint64_t *args, uint32_t index)
{
    return reinterpret_cast<__gm__ T *>(args[index]);
}

__aicore__ inline void awaitKeys()
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void awaitScalarStores()
{
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
}

}  // namespace

extern "C" __attribute__((noinline)) __aicore__ void mk_direct_moe_route_impl(
    __gm__ const uint64_t *args, const PkNativeSystemArgs *)
{
    const uint32_t lane = AscendC::GetBlockIdx();
    constexpr uint32_t lanes = ROUTE_LANES;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> keysBuf, activationBuf, scaleBuf, inverseBuf, countBuf;
    pipe.InitBuffer(keysBuf, kKeysBytes);
    pipe.InitBuffer(activationBuf, ROUTE_WIDTH);
    pipe.InitBuffer(scaleBuf, kScaleBytes);
    pipe.InitBuffer(inverseBuf, 32);
    pipe.InitBuffer(countBuf, kGroupTile * sizeof(int64_t));

    AscendC::GlobalTensor<uint8_t> x, scales, out, outScales;
    AscendC::GlobalTensor<int32_t> keys, inverse;
    AscendC::GlobalTensor<int64_t> counts;
    x.SetGlobalBuffer(address<uint8_t>(args, 0), ROUTE_ROWS * ROUTE_WIDTH);
    scales.SetGlobalBuffer(address<uint8_t>(args, 1), ROUTE_ROWS * kScaleBytes);
    keys.SetGlobalBuffer(address<int32_t>(args, 2), kPositions);
    out.SetGlobalBuffer(address<uint8_t>(args, 3), kPositions * ROUTE_WIDTH);
    outScales.SetGlobalBuffer(address<uint8_t>(args, 4), kPositions * kScaleBytes);
    inverse.SetGlobalBuffer(address<int32_t>(args, 5), kPositions);
    counts.SetGlobalBuffer(address<int64_t>(args, 6), ROUTE_EXPERTS);

    auto localKeys = keysBuf.Get<int32_t>();
    AscendC::DataCopy(localKeys, keys, kPositions);
    awaitKeys();
    auto localInverse = inverseBuf.Get<int32_t>();
    auto localActivation = activationBuf.Get<uint8_t>();
    auto localScale = scaleBuf.Get<uint8_t>();

    for (uint32_t position = lane; position < kPositions; position += lanes) {
        const uint32_t token = position / ROUTE_TOPK;
        AscendC::DataCopy(localActivation, x[token * ROUTE_WIDTH], ROUTE_WIDTH);
        AscendC::DataCopy(localScale, scales[token * kScaleBytes], kScaleBytes);

        const int32_t expert = localKeys.GetValue(position);
        int32_t row = 0;
        for (uint32_t other = 0; other < kPositions; ++other) {
            const int32_t otherExpert = localKeys.GetValue(other);
            row += otherExpert < expert || (otherExpert == expert && other < position);
        }
        localInverse.SetValue(0, row);
        awaitScalarStores();
        AscendC::DataCopyPad(inverse[position], localInverse, {1, sizeof(int32_t), 0, 0, 0});

        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(out[row * ROUTE_WIDTH], localActivation, ROUTE_WIDTH);
        AscendC::DataCopy(outScales[row * kScaleBytes], localScale, kScaleBytes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    auto localCounts = countBuf.Get<int64_t>();
    for (uint32_t first = lane * kGroupTile; first < ROUTE_EXPERTS; first += lanes * kGroupTile) {
        int64_t count0 = 0, count1 = 0, count2 = 0, count3 = 0;
        for (uint32_t position = 0; position < kPositions; ++position) {
            const auto expert = localKeys.GetValue(position);
            count0 += expert == static_cast<int32_t>(first);
            count1 += expert == static_cast<int32_t>(first + 1);
            count2 += expert == static_cast<int32_t>(first + 2);
            count3 += expert == static_cast<int32_t>(first + 3);
        }
        localCounts.SetValue(0, count0);
        localCounts.SetValue(1, count1);
        localCounts.SetValue(2, count2);
        localCounts.SetValue(3, count3);
        awaitScalarStores();
        AscendC::DataCopy(counts[first], localCounts, kGroupTile);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
}

extern "C" __global__ __aicore__ void mk_direct_moe_route(GM_ADDR, GM_ADDR, GM_ADDR) {}

static const FunLevelKType mkType __attribute__((used, section(".ascend.meta.mk_direct_moe_route"))) = {
    {{F_TYPE_KTYPE, sizeof(unsigned int)}, K_TYPE_AIV}};

SK_BIND(mk_direct_moe_route, 0, mk_direct_moe_route_impl, mk_direct_moe_route_impl,
        mk_direct_moe_route_impl, mk_direct_moe_route_impl);
