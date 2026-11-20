#ifndef ROPE_FP32_KERNEL_H
#define ROPE_FP32_KERNEL_H

#include "rope_base_kernel.h"

using namespace AscendC;

template <typename T>
class RopeWithSinCosCacheF32 : public RopeWithSinCosCacheBase<T> {
public:
    __aicore__ inline RopeWithSinCosCacheF32(){};
    __aicore__ inline void Init(GM_ADDR position_id, GM_ADDR query_in, GM_ADDR key_in, GM_ADDR cos_sin_cache,
                                GM_ADDR query_out, GM_ADDR key_out,
                                const RopeWithSinCosCacheTilingData& tiling_data, TPipe *pipe, uint32_t coreIdx);
    __aicore__ inline void Process();                          
    __aicore__ inline void Compute(uint64_t index, uint64_t loopN);

protected:

    static constexpr uint64_t BLOCK_SIZE = 32;
    static constexpr uint64_t ROPE_BUFFER_NUM = 1;
    static constexpr uint64_t ELE_NUM_FP32 = 8;
    static constexpr uint64_t MASK = 64;
    uint64_t blockOffset;
    uint16_t headBlockLen{0};
    uint16_t rotaryBlockLen{0};
    uint16_t calBlockLen{0};
    uint64_t q_size;
    uint64_t k_size;
    uint64_t num_heads_max;

    GlobalTensor<uint64_t> position_id_GM;
    GlobalTensor<T> query_in_GM;
    GlobalTensor<T> key_in_GM;
    GlobalTensor<T> cos_sin_cache_GM;

    GlobalTensor<T> queryGM;
    GlobalTensor<T> keyGM;

    TQue<QuePosition::VECIN, ROPE_BUFFER_NUM> inQQue, inQueueCosSinCache;
    TQue<QuePosition::VECOUT, ROPE_BUFFER_NUM> outQue;
    TBuf<QuePosition::VECCALC> reverseBuf, negOneBuf, cosSinBuf, temp1, offsetBuf, inQueCalBuf;
};

template <typename T>
__aicore__ inline void RopeWithSinCosCacheF32<T>::Init(GM_ADDR position_id, GM_ADDR query_in, GM_ADDR key_in, GM_ADDR cos_sin_cache,
                            GM_ADDR query_out, GM_ADDR key_out,
                            const RopeWithSinCosCacheTilingData& tiling_data, TPipe *pipe, uint32_t coreIdx) {

    this->InitData(tiling_data, coreIdx);
    headBlockLen = static_cast<uint16_t>(this->head_size / ELE_NUM_FP32);
    rotaryBlockLen = static_cast<uint16_t>(this->rotary_dim / ELE_NUM_FP32);
    calBlockLen = rotaryBlockLen / 2;
    num_heads_max = (this->num_q_heads > this->num_kv_heads) ? this->num_q_heads:this->num_kv_heads;

    if (this->blockIdx_ < this->front_core) {
        blockOffset = this->num_tokens_each_front_core * this->blockIdx_;
    } else {
        blockOffset = this->num_tokens_each_front_core * (this->front_core) + (this->blockIdx_ - this->front_core) * this->num_tokens_each_tail_core;
    }

    position_id_GM.SetGlobalBuffer((__gm__ uint64_t*)position_id + blockOffset);
    query_in_GM.SetGlobalBuffer((__gm__ T*)query_in + blockOffset * this->num_q_heads * this->head_size);
    key_in_GM.SetGlobalBuffer((__gm__ T*)key_in + blockOffset * this->num_kv_heads * this->head_size);
    cos_sin_cache_GM.SetGlobalBuffer((__gm__ T*)cos_sin_cache);

    queryGM.SetGlobalBuffer((__gm__ T*)query_out + blockOffset * this->num_q_heads * this->head_size);
    keyGM.SetGlobalBuffer((__gm__ T*)key_out + blockOffset * this->num_kv_heads * this->head_size);

    pipe->InitBuffer(inQQue, ROPE_BUFFER_NUM, this->num_tokens_each_loop_current_core * num_heads_max * this->head_size * sizeof(T));
    pipe->InitBuffer(inQueueCosSinCache, ROPE_BUFFER_NUM, this->num_tokens_each_loop_current_core * this->rotary_dim * sizeof(T));
    pipe->InitBuffer(outQue, ROPE_BUFFER_NUM, this->num_tokens_each_loop_current_core * num_heads_max * this->head_size * sizeof(T));
    pipe->InitBuffer(reverseBuf, this->num_tokens_each_loop_current_core * num_heads_max * this->rotary_dim * sizeof(T));
    pipe->InitBuffer(negOneBuf, this->num_tokens_each_loop_current_core * num_heads_max * this->rotary_dim * sizeof(T));
    pipe->InitBuffer(cosSinBuf, this->num_tokens_each_loop_current_core * num_heads_max * this->rotary_dim * sizeof(T));
    pipe->InitBuffer(inQueCalBuf, this->num_tokens_each_loop_current_core * num_heads_max * this->rotary_dim * sizeof(T));

    if (this->is_neox_style == 0) {
        pipe->InitBuffer(temp1, this->num_tokens_each_loop_current_core * num_heads_max * this->rotary_dim * sizeof(T));
        pipe->InitBuffer(offsetBuf, this->rotary_dim * sizeof(uint32_t));
    } else {
        pipe->InitBuffer(temp1, 0 * sizeof(T));
        pipe->InitBuffer(offsetBuf, 0 * sizeof(uint32_t));
    }
}

template <typename T>
__aicore__ inline void RopeWithSinCosCacheF32<T>::Compute(uint64_t index, uint64_t loopN) {

    q_size = this->num_q_heads * this->head_size;
    k_size = this->num_kv_heads * this->head_size;
    uint64_t offset = index * this->num_tokens_each_loop_current_core * q_size;
    uint64_t offsetk = index * this->num_tokens_each_loop_current_core * k_size;
    uint64_t offsetCosSin = index * loopN * this->rotary_dim;

    uint32_t dstShape_[] = {static_cast<uint32_t>(this->num_heads_max), static_cast<uint32_t>(this->rotary_dim)};
    uint32_t dstShape_4Negone_[] = {static_cast<uint32_t>(loopN * this->num_heads_max), static_cast<uint32_t>(this->rotary_dim)};
    uint32_t srcShape_[] = {1, static_cast<uint32_t>(this->rotary_dim)};
    
    LocalTensor<T> inLocal = inQQue.AllocTensor<T>();
    LocalTensor<T> inCosSin = inQueueCosSinCache.AllocTensor<T>();
    LocalTensor<T> outLocal = outQue.AllocTensor<T>();
    LocalTensor<T> reverseQ = reverseBuf.Get<T>();
    LocalTensor<T> negOne = negOneBuf.Get<T>();
    LocalTensor<T> cosSin = cosSinBuf.Get<T>();
    LocalTensor<uint32_t> offsetLocal = offsetBuf.Get<uint32_t>();
    LocalTensor<T> temp1Local = temp1.Get<T>();
    LocalTensor<T> inQueCalLocal = inQueCalBuf.Get<T>();

    DataCopy(inLocal, query_in_GM[offset], {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_q_heads * headBlockLen), static_cast<uint16_t>(this->q_leading_dimension / ELE_NUM_FP32 - this->q_size / ELE_NUM_FP32), 0});
    pipe_barrier(PIPE_ALL);

    if (this->is_neox_style == 0) {
        pipe_barrier(PIPE_ALL);
        DataCopy(temp1Local, inLocal, {static_cast<uint16_t>(loopN * this->num_q_heads), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), 0});
        pipe_barrier(PIPE_ALL);

        uint64_t rsv = 0;
        for(uint32_t i = 0; i < loopN * this->num_q_heads; i++) {
            GatherMask(inQueCalLocal[i * this->rotary_dim], temp1Local[i * this->rotary_dim], static_cast<uint8_t>(1), true, this->rotary_dim, {1, 1, 0, 0}, rsv);
            pipe_barrier(PIPE_ALL);
            GatherMask(inQueCalLocal[i * this->rotary_dim + this->rotary_dim / 2], temp1Local[i * this->rotary_dim], static_cast<uint8_t>(2), true, this->rotary_dim, {1, 1, 0, 0}, rsv);
            pipe_barrier(PIPE_ALL);
        }
    } else {
        pipe_barrier(PIPE_ALL);
        DataCopy(inQueCalLocal, inLocal, {static_cast<uint16_t>(loopN * this->num_q_heads), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), 0});
        pipe_barrier(PIPE_ALL);
    }

    DataCopy(reverseQ, inQueCalLocal[this->rotary_dim/2], {static_cast<uint16_t>(loopN * this->num_q_heads), calBlockLen, calBlockLen, calBlockLen});
    pipe_barrier(PIPE_ALL);
    DataCopy(reverseQ[this->rotary_dim/2], inQueCalLocal, {static_cast<uint16_t>(loopN * this->num_q_heads), calBlockLen, calBlockLen, calBlockLen});
    pipe_barrier(PIPE_ALL);

    float One = 1.0;
    float None = -1.0;
    Duplicate<float>(negOne, None, this->rotary_dim / 2);
    Duplicate<float>(negOne[this->rotary_dim / 2], One, this->rotary_dim / 2);
    pipe_barrier(PIPE_ALL);

    Broadcast<float, 2, 0, false>(negOne[this->rotary_dim], negOne, dstShape_4Negone_, srcShape_);
    pipe_barrier(PIPE_ALL);
    uint64_t localStartAddr = 0;
    for (uint32_t i = 0; i < loopN; ++i) {
        pipe_barrier(PIPE_ALL);
        uint64_t offsetPos = this->num_tokens_each_loop_current_core * index + i;
        if (this->mrope_section0 > 0) {
            uint64_t pos0 = position_id_GM.GetValue(offsetPos);
            uint64_t pos1 = position_id_GM.GetValue(offsetPos + this->num_tokens);
            uint64_t pos2 = position_id_GM.GetValue(offsetPos + 2 * this->num_tokens);

            uint8_t padding2 = ((this->mrope_section0 + this->mrope_section1) * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 + static_cast<uint16_t>(this->mrope_section1) - padding2], cos_sin_cache_GM[pos2 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0 + this->mrope_section1)], {1, static_cast<uint16_t>(this->mrope_section2 * sizeof(float)), 0, 0}, {true, padding2, 0, 0});
            pipe_barrier(PIPE_ALL);
            uint8_t padding1 = (this->mrope_section0 * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 - padding1], cos_sin_cache_GM[pos1 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0)], {1, static_cast<uint16_t>(this->mrope_section1 * sizeof(float)), 0, 0}, {true, padding1, 0, 0});
            pipe_barrier(PIPE_ALL);
            DataCopyPad(inCosSin, cos_sin_cache_GM[pos0 * this->rotary_dim], {1, static_cast<uint16_t>(this->mrope_section0 * sizeof(float)), 0, 0}, {false, 0, 0, 0});
            pipe_barrier(PIPE_ALL);
        } else {
            uint64_t pos = position_id_GM.GetValue(offsetPos);
            pipe_barrier(PIPE_ALL);
            DataCopy(inCosSin, cos_sin_cache_GM[pos * this->rotary_dim], {1, calBlockLen, 0, 0});
            pipe_barrier(PIPE_ALL);
        }

        DataCopy(inCosSin[this->rotary_dim / 2], inCosSin, {1, calBlockLen, 0, 0});
        pipe_barrier(PIPE_ALL);
        Broadcast<float, 2, 0, false>(cosSin[localStartAddr], inCosSin, dstShape_, srcShape_);
        localStartAddr += this->num_q_heads * this->rotary_dim;
    }
    pipe_barrier(PIPE_ALL);
    Mul(inQueCalLocal, cosSin, inQueCalLocal, loopN * this->num_q_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);
    Mul(reverseQ, negOne, reverseQ, loopN * this->num_q_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);
    localStartAddr = 0;
    for (uint32_t i = 0; i < loopN; ++i) {
        pipe_barrier(PIPE_ALL);
        uint64_t offsetPos = this->num_tokens_each_loop_current_core * index + i;
        if (this->mrope_section0 > 0) {
            uint64_t pos0 = position_id_GM.GetValue(offsetPos);
            uint64_t pos1 = position_id_GM.GetValue(offsetPos + this->num_tokens);
            uint64_t pos2 = position_id_GM.GetValue(offsetPos + 2 * this->num_tokens);

            uint8_t padding2 = ((this->mrope_section0 + this->mrope_section1) * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 + static_cast<uint16_t>(this->mrope_section1) - padding2], cos_sin_cache_GM[pos2 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0 + this->mrope_section1) + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section2 * sizeof(float)), 0, 0}, {true, padding2, 0, 0});
            pipe_barrier(PIPE_ALL);
            uint8_t padding1 = (this->mrope_section0 * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 - padding1], cos_sin_cache_GM[pos1 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0) + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section1 * sizeof(float)), 0, 0}, {true, padding1, 0, 0});
            pipe_barrier(PIPE_ALL);
            DataCopyPad(inCosSin, cos_sin_cache_GM[pos0 * this->rotary_dim + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section0 * sizeof(float)), 0, 0}, {false, 0, 0, 0});
            pipe_barrier(PIPE_ALL);
        } else {
            uint64_t pos = position_id_GM.GetValue(offsetPos);
            pipe_barrier(PIPE_ALL);
            DataCopy(inCosSin, cos_sin_cache_GM[pos * this->rotary_dim + this->rotary_dim / 2], {1, calBlockLen, 0, 0});
            pipe_barrier(PIPE_ALL);
        }
        DataCopy(inCosSin[this->rotary_dim / 2], inCosSin, {1, calBlockLen, 0, 0});
        pipe_barrier(PIPE_ALL);
        Broadcast<float, 2, 0, false>(cosSin[localStartAddr], inCosSin, dstShape_, srcShape_);
        localStartAddr += this->num_q_heads * this->rotary_dim;
    }
    pipe_barrier(PIPE_ALL);
    Mul(reverseQ, cosSin, reverseQ, loopN * this->num_q_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);
    
    if (this->is_neox_style == 0) {
        Add(temp1Local, reverseQ, inQueCalLocal, loopN * this->num_q_heads * this->rotary_dim);
        pipe_barrier(PIPE_ALL);
        for(uint32_t i = 0; i < this->rotary_dim / 2; i++) {
            offsetLocal.SetValue(i * 2, i * 4);
            offsetLocal.SetValue(i * 2 + 1, (this->rotary_dim / 2 + i) * 4);
        }
        for(uint32_t i = 0; i < loopN * this->num_q_heads; i++) {
            Gather(inQueCalLocal[i * this->rotary_dim], temp1Local[i * this->rotary_dim], offsetLocal, (uint32_t)0, this->rotary_dim);
            pipe_barrier(PIPE_ALL);
        }
    } else {
        Add(inQueCalLocal, reverseQ, inQueCalLocal, loopN * this->num_q_heads * this->rotary_dim);
        pipe_barrier(PIPE_ALL);
    }

    if (this->head_size != this->rotary_dim) {
        DataCopy(outLocal, inQueCalLocal, {static_cast<uint16_t>(loopN * this->num_q_heads), static_cast<uint16_t>(rotaryBlockLen), 0, static_cast<uint16_t>(headBlockLen - rotaryBlockLen)});
        pipe_barrier(PIPE_ALL);
        DataCopy(outLocal[this->rotary_dim], inLocal[this->rotary_dim], {static_cast<uint16_t>(loopN * this->num_q_heads), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(rotaryBlockLen)});
        pipe_barrier(PIPE_ALL);
    } else {
        DataCopy(outLocal, inQueCalLocal, {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_q_heads * headBlockLen), 0, 0});
        pipe_barrier(PIPE_ALL);
    }
    DataCopy(queryGM[offset], outLocal, {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_q_heads * headBlockLen), 0, 0});
    pipe_barrier(PIPE_ALL);
    // key的处理
    DataCopy(inLocal, key_in_GM[offsetk], {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_kv_heads * headBlockLen), static_cast<uint16_t>(this->k_leading_dimension / ELE_NUM_FP32 - this->k_size / ELE_NUM_FP32), 0});
    pipe_barrier(PIPE_ALL);

    if(this->is_neox_style == 0) {
        pipe_barrier(PIPE_ALL);
        DataCopy(temp1Local, inLocal, {static_cast<uint16_t>(loopN * this->num_kv_heads), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), 0});
        pipe_barrier(PIPE_ALL);
        uint64_t rsv = 0;
        for(uint32_t i = 0; i < loopN * this->num_kv_heads; i++) {
            GatherMask(inQueCalLocal[i * this->rotary_dim], temp1Local[i * this->rotary_dim], static_cast<uint8_t>(1), true, this->rotary_dim, {1, 1, 0, 0}, rsv);
            pipe_barrier(PIPE_ALL);
            GatherMask(inQueCalLocal[i * this->rotary_dim + this->rotary_dim / 2], temp1Local[i * this->rotary_dim], static_cast<uint8_t>(2), true, this->rotary_dim, {1, 1, 0, 0}, rsv);
            pipe_barrier(PIPE_ALL);
        }
    } else {
        pipe_barrier(PIPE_ALL);
        DataCopy(inQueCalLocal, inLocal, {static_cast<uint16_t>(loopN * this->num_kv_heads), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), 0});
        pipe_barrier(PIPE_ALL);
    }
    DataCopy(reverseQ, inQueCalLocal[this->rotary_dim / 2], {static_cast<uint16_t>(loopN * this->num_kv_heads), calBlockLen, calBlockLen, calBlockLen});
    pipe_barrier(PIPE_ALL);
    DataCopy(reverseQ[this->rotary_dim / 2], inQueCalLocal, {static_cast<uint16_t>(loopN * this->num_kv_heads), calBlockLen, calBlockLen, calBlockLen});
    pipe_barrier(PIPE_ALL);

    localStartAddr = 0;
    for (uint32_t i = 0; i < loopN; ++i) {
        pipe_barrier(PIPE_ALL);
        uint64_t offsetPos = this->num_tokens_each_loop_current_core * index + i;
        
        if (this->mrope_section0 > 0) {
            uint64_t pos0 = position_id_GM.GetValue(offsetPos);
            uint64_t pos1 = position_id_GM.GetValue(offsetPos + this->num_tokens);
            uint64_t pos2 = position_id_GM.GetValue(offsetPos + 2 * this->num_tokens);

            uint8_t padding2 = ((this->mrope_section0 + this->mrope_section1) * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 + static_cast<uint16_t>(this->mrope_section1) - padding2], cos_sin_cache_GM[pos2 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0 + this->mrope_section1)], {1, static_cast<uint16_t>(this->mrope_section2 * sizeof(float)), 0, 0}, {true, padding2, 0, 0});
            pipe_barrier(PIPE_ALL);
            uint8_t padding1 = (this->mrope_section0 * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 - padding1], cos_sin_cache_GM[pos1 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0)], {1, static_cast<uint16_t>(this->mrope_section1 * sizeof(float)), 0, 0}, {true, padding1, 0, 0});
            pipe_barrier(PIPE_ALL);
            DataCopyPad(inCosSin, cos_sin_cache_GM[pos0 * this->rotary_dim], {1, static_cast<uint16_t>(this->mrope_section0 * sizeof(float)), 0, 0}, {false, 0, 0, 0});
            pipe_barrier(PIPE_ALL);
        } else {
            uint64_t pos = position_id_GM.GetValue(offsetPos);
            pipe_barrier(PIPE_ALL);
            DataCopy(inCosSin, cos_sin_cache_GM[pos * this->rotary_dim], {1, calBlockLen, 0, 0});
            pipe_barrier(PIPE_ALL);
        }

        DataCopy(inCosSin[this->rotary_dim / 2], inCosSin, {1, calBlockLen, 0, 0});
        pipe_barrier(PIPE_ALL);
        Broadcast<float, 2, 0, false>(cosSin[localStartAddr], inCosSin, dstShape_, srcShape_);
        localStartAddr += this->num_kv_heads * this->rotary_dim;
    }

    pipe_barrier(PIPE_ALL);
    Mul(inQueCalLocal, cosSin, inQueCalLocal, loopN * this->num_kv_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);
    Mul(reverseQ, negOne, reverseQ, loopN * this->num_kv_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);

    localStartAddr = 0;
    for (uint32_t i = 0; i < loopN; ++i) {
        pipe_barrier(PIPE_ALL);
        uint64_t offsetPos = this->num_tokens_each_loop_current_core * index + i;
        if (this->mrope_section0 > 0) {
            uint64_t pos0 = position_id_GM.GetValue(offsetPos);
            uint64_t pos1 = position_id_GM.GetValue(offsetPos + this->num_tokens);
            uint64_t pos2 = position_id_GM.GetValue(offsetPos + 2 * this->num_tokens);

            uint8_t padding2 = ((this->mrope_section0 + this->mrope_section1) * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 + static_cast<uint16_t>(this->mrope_section1) - padding2], cos_sin_cache_GM[pos2 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0 + this->mrope_section1) + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section2 * sizeof(float)), 0, 0}, {true, padding2, 0, 0});
            pipe_barrier(PIPE_ALL);
            uint8_t padding1 = (this->mrope_section0 * sizeof(float) % BLOCK_SIZE) / sizeof(float);
            DataCopyPad(inCosSin[this->mrope_section0 - padding1], cos_sin_cache_GM[pos1 * this->rotary_dim + static_cast<uint16_t>(this->mrope_section0) + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section1 * sizeof(float)), 0, 0}, {true, padding1, 0, 0});
            pipe_barrier(PIPE_ALL);
            DataCopyPad(inCosSin, cos_sin_cache_GM[pos0 * this->rotary_dim + this->rotary_dim / 2], {1, static_cast<uint16_t>(this->mrope_section0 * sizeof(float)), 0, 0}, {false, 0, 0, 0});
            pipe_barrier(PIPE_ALL);
        } else {
            uint64_t pos = position_id_GM.GetValue(offsetPos);
            pipe_barrier(PIPE_ALL);
            DataCopy(inCosSin, cos_sin_cache_GM[pos * this->rotary_dim + this->rotary_dim / 2], {1, calBlockLen, 0, 0});
            pipe_barrier(PIPE_ALL);
        }
        DataCopy(inCosSin[this->rotary_dim / 2], inCosSin, {1, calBlockLen, 0, 0});
        pipe_barrier(PIPE_ALL);
        Broadcast<float, 2, 0, false>(cosSin[localStartAddr], inCosSin, dstShape_, srcShape_);
        localStartAddr += this->num_kv_heads * this->rotary_dim;
    }
    pipe_barrier(PIPE_ALL);
    Mul(reverseQ, cosSin, reverseQ, loopN * this->num_kv_heads * this->rotary_dim);
    pipe_barrier(PIPE_ALL);
    
    if (this->is_neox_style == 0) {
        Add(temp1Local, reverseQ, inQueCalLocal, loopN * this->num_kv_heads * this->rotary_dim);
        pipe_barrier(PIPE_ALL);

        for(uint32_t i = 0; i < loopN * this->num_kv_heads; i++) {
            Gather(inQueCalLocal[i * this->rotary_dim], temp1Local[i * this->rotary_dim], offsetLocal, (uint32_t)0, this->rotary_dim);
            pipe_barrier(PIPE_ALL);
        }
    } else {
        Add(inQueCalLocal, reverseQ, inQueCalLocal, loopN * this->num_kv_heads * this -> rotary_dim);
        pipe_barrier(PIPE_ALL);
    }

    if(this->head_size != this->rotary_dim) {
        DataCopy(outLocal, inQueCalLocal, {static_cast<uint16_t>(loopN * this->num_kv_heads), static_cast<uint16_t>(rotaryBlockLen), 0, static_cast<uint16_t>(headBlockLen - rotaryBlockLen)});
        pipe_barrier(PIPE_ALL);

        DataCopy(outLocal[this->rotary_dim], inLocal[this->rotary_dim], {static_cast<uint16_t>(loopN * this->num_kv_heads), static_cast<uint16_t>(headBlockLen - rotaryBlockLen), static_cast<uint16_t>(rotaryBlockLen), static_cast<uint16_t>(rotaryBlockLen)});
        pipe_barrier(PIPE_ALL);
    } else {
        DataCopy(outLocal, inQueCalLocal, {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_kv_heads * headBlockLen), 0, 0});
        pipe_barrier(PIPE_ALL);
    }


    DataCopy(keyGM[offsetk], outLocal, {static_cast<uint16_t>(loopN), static_cast<uint16_t>(this->num_kv_heads * headBlockLen), 0, 0});
    pipe_barrier(PIPE_ALL);

    
    inQueueCosSinCache.FreeTensor(inCosSin);
    inQQue.FreeTensor(inLocal);
    outQue.FreeTensor(outLocal);
}


template <typename T>
__aicore__ inline void RopeWithSinCosCacheF32<T>::Process() {
    for (uint64_t n = 0; n < this->loop_time_current_core - 1 ; n++) {
        Compute(n, this->num_tokens_each_loop_current_core);
    }
    if (this->num_tokens_last_loop_current_core == 0) {
        Compute(this->loop_time_current_core - 1, this->num_tokens_each_loop_current_core);
    } else {
        Compute(this->loop_time_current_core - 1, this->num_tokens_last_loop_current_core);
    }
}

#endif