#ifndef ROPE_BASE_KERNEL_H
#define ROPE_BASE_KERNEL_H

#include "kernel_operator.h"

using namespace AscendC;
using AscendC::HardEvent;
using AscendC::Duplicate;

template <typename T>
class RopeWithSinCosCacheBase {
public:
    //构造函数
    __aicore__ inline RopeWithSinCosCacheBase(){};
    __aicore__ inline void InitData(const RopeWithSinCosCacheTilingData& tilingData, uint32_t coreIdx);
    __aicore__ inline void SToMTE2Sync();
    __aicore__ inline void MTE2ToSSync();
    __aicore__ inline void SToMTE3Sync();
    __aicore__ inline void MTE3ToSSync();
    __aicore__ inline void SToVSync();
    __aicore__ inline void MTE3ToVSync();

protected:
    uint32_t blockIdx_;
    uint64_t core_num_use;
    uint64_t num_tokens;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t rotary_dim;
    uint64_t mrope_section0;
    uint64_t mrope_section1;
    uint64_t mrope_section2;
    uint64_t head_size;
    uint64_t q_leading_dimension;
    uint64_t k_leading_dimension;
    uint64_t front_core;
    uint64_t tail_core;
    uint64_t num_tokens_each_front_core;
    uint64_t num_tokens_each_tail_core;
    uint64_t is_neox_style;

    uint64_t loop_time_current_core{0};   // 当前核批处理数据轮数
    uint64_t num_tokens_each_loop_current_core{0};  // 当前核每轮处理的token数
    uint64_t num_tokens_last_loop_current_core{0};  // 当前核最后一轮轮处理的token数

    int32_t eventIDSToMTE2 = 0;
    int32_t eventIDMTE2ToS = 1;
    int32_t eventIDSToMTE3 = 2;
    int32_t eventIDMTE3ToS = 3;
    int32_t eventIDSToV = 4;
    int32_t eventIDMTE3ToV = 5;
};

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::InitData(
    const RopeWithSinCosCacheTilingData& tilingData, uint32_t coreIdx)
{
    // blockIdx_ = AscendC::GetBlockIdx();
    blockIdx_ = coreIdx;

    core_num_use = tilingData.core_num_use;
    num_tokens = tilingData.num_tokens;
    num_q_heads = tilingData.num_q_heads;
    num_kv_heads = tilingData.num_kv_heads;
    rotary_dim = tilingData.rotary_dim;
    mrope_section0 = tilingData.mrope_section0;
    mrope_section1 = tilingData.mrope_section1;
    mrope_section2 = tilingData.mrope_section2;
    head_size = tilingData.head_size;
    q_leading_dimension = tilingData.q_leading_dimension;
    k_leading_dimension = tilingData.k_leading_dimension;
    front_core = tilingData.front_core;
    tail_core = tilingData.tail_core;
    num_tokens_each_front_core = tilingData.num_tokens_each_front_core;
    num_tokens_each_tail_core = tilingData.num_tokens_each_tail_core;
    is_neox_style = tilingData.isNeoxStyle;

    loop_time_current_core = (blockIdx_ < front_core) ? 
        tilingData.loop_time_each_front_core : tilingData.loop_time_each_tail_core;
    num_tokens_each_loop_current_core = (blockIdx_ < front_core) ? 
        tilingData.num_tokens_front_core_each_loop : tilingData.num_tokens_tail_core_each_loop;
    num_tokens_last_loop_current_core = (blockIdx_ < front_core) ? 
        tilingData.num_tokens_front_core_last_loop : tilingData.num_tokens_tail_core_last_loop;
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::SToMTE2Sync()
{
    SetFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
    WaitFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::MTE2ToSSync()
{
    SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::SToMTE3Sync()
{
    SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
    WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::MTE3ToSSync()
{
    SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::SToVSync()
{
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheBase<T>::MTE3ToVSync()
{
    SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
}

#endif