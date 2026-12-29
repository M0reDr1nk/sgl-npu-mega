#include "kernel_operator.h"

namespace {

template <typename T>
__aicore__ inline __gm__ T *address(const __gm__ uint64_t *args, uint32_t index)
{
    return reinterpret_cast<__gm__ T *>(args[index]);
}

__aicore__ inline void waitForInput()
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void waitForScalarWrites()
{
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
}

constexpr uint32_t kRowsPerCopy = 32;
constexpr float kExcluded = -__builtin_inff();

}  // namespace

extern "C" __attribute__((noinline)) __aicore__ void mk_expert_pool_bias_impl(
    __gm__ const uint64_t *args)
{
    const uint32_t firstExpert = AscendC::GetBlockIdx() * POOL_EXPERT_TILE;
    AscendC::GlobalTensor<int32_t> expertIds, rowVotes;
    AscendC::GlobalTensor<float> correctionBias, maskedBias;
    expertIds.SetGlobalBuffer(address<int32_t>(args, 0), POOL_ROWS * POOL_TOP_K);
    rowVotes.SetGlobalBuffer(address<int32_t>(args, 1), POOL_ROWS);
    correctionBias.SetGlobalBuffer(address<float>(args, 2), POOL_EXPERTS);
    maskedBias.SetGlobalBuffer(address<float>(args, 3), POOL_EXPERTS);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idBuf, voteBuf, biasBuf;
    pipe.InitBuffer(idBuf, kRowsPerCopy * POOL_TOP_K * sizeof(int32_t));
    pipe.InitBuffer(voteBuf, kRowsPerCopy * sizeof(int32_t));
    pipe.InitBuffer(biasBuf, POOL_EXPERT_TILE * sizeof(float));
    auto localIds = idBuf.Get<int32_t>();
    auto localVotes = voteBuf.Get<int32_t>();
    auto localBias = biasBuf.Get<float>();
    bool seen[POOL_EXPERT_TILE] = {};
    for (uint32_t firstRow = 0; firstRow < POOL_ROWS; firstRow += kRowsPerCopy) {
        const uint32_t remaining = POOL_ROWS - firstRow;
        const uint32_t rows = remaining < kRowsPerCopy ? remaining : kRowsPerCopy;
        AscendC::DataCopy(localIds, expertIds[firstRow * POOL_TOP_K], rows * POOL_TOP_K);
        AscendC::DataCopyPad(localVotes, rowVotes[firstRow], {1, rows * 4, 0, 0, 0}, {false, 0, 0, 0});
        waitForInput();
        for (uint32_t row = 0; row < rows; ++row) {
            const int32_t votes = localVotes.GetValue(row);
            for (int32_t vote = 0; vote < votes && vote < POOL_TOP_K; ++vote) {
                // CANN's 10005 router returns IDs in descending corrected score order.
                const uint32_t offset = static_cast<uint32_t>(localIds.GetValue(row * POOL_TOP_K + vote))
                    - firstExpert;
                if (offset < POOL_EXPERT_TILE) {
                    seen[offset] = true;
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::DataCopy(localBias, correctionBias[firstExpert], POOL_EXPERT_TILE);
    waitForInput();
    for (uint32_t expert = 0; expert < POOL_EXPERT_TILE; ++expert) {
        if (!seen[expert]) {
            localBias.SetValue(expert, kExcluded);
        }
    }
    waitForScalarWrites();
    AscendC::DataCopy(maskedBias[firstExpert], localBias, POOL_EXPERT_TILE);
    AscendC::PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
}

extern "C" __attribute__((noinline)) __aicore__ void mk_expert_pool_select_impl(
    __gm__ const uint64_t *args)
{
    AscendC::GlobalTensor<int32_t> nativeIds, restrictedIds, rowVotes, ids;
    AscendC::GlobalTensor<float> nativeWeights, restrictedWeights, maskedBias, weights;
    nativeWeights.SetGlobalBuffer(address<float>(args, 0), POOL_ROWS * POOL_TOP_K);
    nativeIds.SetGlobalBuffer(address<int32_t>(args, 1), POOL_ROWS * POOL_TOP_K);
    restrictedWeights.SetGlobalBuffer(address<float>(args, 2), POOL_ROWS * POOL_TOP_K);
    restrictedIds.SetGlobalBuffer(address<int32_t>(args, 3), POOL_ROWS * POOL_TOP_K);
    rowVotes.SetGlobalBuffer(address<int32_t>(args, 4), POOL_ROWS);
    maskedBias.SetGlobalBuffer(address<float>(args, 5), POOL_EXPERTS);
    weights.SetGlobalBuffer(address<float>(args, 6), POOL_ROWS * POOL_TOP_K);
    ids.SetGlobalBuffer(address<int32_t>(args, 7), POOL_ROWS * POOL_TOP_K);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idBuf, voteBuf, biasBuf, weightBuf;
    pipe.InitBuffer(idBuf, POOL_TOP_K * sizeof(int32_t));
    pipe.InitBuffer(voteBuf, 32);
    pipe.InitBuffer(biasBuf, POOL_EXPERTS * sizeof(float));
    pipe.InitBuffer(weightBuf, POOL_TOP_K * sizeof(float));
    auto localIds = idBuf.Get<int32_t>();
    auto localVotes = voteBuf.Get<int32_t>();
    auto localBias = biasBuf.Get<float>();
    auto localWeights = weightBuf.Get<float>();

    AscendC::DataCopy(localBias, maskedBias, POOL_EXPERTS);
    waitForInput();
    uint32_t distinct = 0;
    for (uint32_t expert = 0; expert < POOL_EXPERTS && distinct < POOL_TOP_K; ++expert) {
        distinct += localBias.GetValue(expert) != kExcluded;
    }
    for (uint32_t row = AscendC::GetBlockIdx(); row < POOL_ROWS; row += SELECT_BLOCKS) {
        AscendC::DataCopyPad(localVotes, rowVotes[row], {1, sizeof(int32_t), 0, 0, 0}, {false, 0, 0, 0});
        waitForInput();
        const auto offset = row * POOL_TOP_K;
        const int32_t votes = localVotes.GetValue(0);
        if (distinct == POOL_TOP_K && votes >= 0 && votes < POOL_TOP_K) {
            AscendC::DataCopy(localIds, restrictedIds[offset], POOL_TOP_K);
            AscendC::DataCopy(localWeights, restrictedWeights[offset], POOL_TOP_K);
        } else {
            AscendC::DataCopy(localIds, nativeIds[offset], POOL_TOP_K);
            AscendC::DataCopy(localWeights, nativeWeights[offset], POOL_TOP_K);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(ids[offset], localIds, POOL_TOP_K);
        AscendC::DataCopy(weights[offset], localWeights, POOL_TOP_K);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
}

extern "C" __global__ __aicore__ void mk_expert_pool_bias(GM_ADDR, GM_ADDR, GM_ADDR) {}
extern "C" __global__ __aicore__ void mk_expert_pool_select(GM_ADDR, GM_ADDR, GM_ADDR) {}

static const FunLevelKType kBiasType __attribute__((used, section(".ascend.meta.mk_expert_pool_bias"))) = {
    {{F_TYPE_KTYPE, sizeof(unsigned int)}, K_TYPE_AIV}};
static const FunLevelKType kSelectType __attribute__((used, section(".ascend.meta.mk_expert_pool_select"))) = {
    {{F_TYPE_KTYPE, sizeof(unsigned int)}, K_TYPE_AIV}};

SK_BIND(mk_expert_pool_bias, 0, mk_expert_pool_bias_impl, mk_expert_pool_bias_impl,
        mk_expert_pool_bias_impl, mk_expert_pool_bias_impl);
SK_BIND(mk_expert_pool_select, 0, mk_expert_pool_select_impl, mk_expert_pool_select_impl,
        mk_expert_pool_select_impl, mk_expert_pool_select_impl);
