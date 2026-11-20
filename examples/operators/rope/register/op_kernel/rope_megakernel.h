/**
 * Simplified RoPE kernel for MegaKernel execution.
 *
 * Key differences from the original rope_f_bf16_kernel.h:
 * - Uses pipe_barrier(PIPE_V) instead of pipe_barrier(PIPE_ALL)
 *   (PIPE_ALL synchronizes across AI cores and deadlocks in MegaKernel;
 *    PIPE_V synchronizes within a single core's vector pipeline)
 * - Uses tId/tCnt for work distribution (same pattern as rms_norm)
 * - Uses TQue<VECIN>/TQue<VECOUT> + DataCopyPad for GM↔UB transfers
 *   (TBuf<VECCALC> + plain DataCopy does NOT work for GM→UB on A2)
 * - Processes one token per tile (tId = token index)
 * - io[] pointers point to the START of each full tensor; the kernel
 *   uses tId to compute the correct token offset within each tensor
 *
 * NeoX-style RoPE math:
 *   cos_sin_cache layout: [max_pos, rotary_dim] where first half=cos, second half=sin
 *   For query[key] with shape [num_heads, head_dim]:
 *     out[:half]   = q[:half] * cos - q[half:] * sin
 *     out[half:]   = q[half:] * cos + q[:half] * sin
 *   where half = rotary_dim / 2 (for Qwen3: half = 64, head_dim = 128 = rotary_dim)
 */
#ifndef ROPE_MEGAKERNEL_H
#define ROPE_MEGAKERNEL_H

#include "kernel_operator.h"
#include "../op_host/rope_tiling_data.h"

using namespace AscendC;

static constexpr int ROPE_BUFFER_NUM = 1;

template <typename T>
class KernelRopeNeoX {
public:
    __aicore__ inline KernelRopeNeoX() {}

    __aicore__ inline void Init(GM_ADDR position, GM_ADDR query_in, GM_ADDR key_in,
                                GM_ADDR cos_sin_cache, GM_ADDR query_out, GM_ADDR key_out,
                                const RopeWithSinCosCacheTilingData& tiling,
                                uint32_t tId, uint32_t tCnt);

    __aicore__ inline void Process();

private:
    // Global memory tensors (pointing to current token's data)
    GlobalTensor<uint64_t> positionGm_;
    GlobalTensor<T> queryInGm_;
    GlobalTensor<T> keyInGm_;
    GlobalTensor<T> cosSinGm_;
    GlobalTensor<T> queryOutGm_;
    GlobalTensor<T> keyOutGm_;

    // UB buffers: TQue for I/O, TBuf for compute
    TPipe pipe_;
    TQue<QuePosition::VECIN, ROPE_BUFFER_NUM> inQueueX_;       // head_size elements in T
    TQue<QuePosition::VECIN, ROPE_BUFFER_NUM> inQueueCosSin_;  // rotary_dim elements in T
    TQue<QuePosition::VECOUT, ROPE_BUFFER_NUM> outQueue_;       // head_size elements in T
    TBuf<TPosition::VECCALC> xFp32Buf_;     // head_size elements in float
    TBuf<TPosition::VECCALC> cosSinFp32Buf_;// rotary_dim elements in float
    TBuf<TPosition::VECCALC> outFp32Buf_;   // head_size elements in float
    TBuf<TPosition::VECCALC> tempBuf_;      // rotary_dim/2 elements in float

    // Tiling parameters
    uint64_t numQHeads_;
    uint64_t numKVHeads_;
    uint64_t headSize_;
    uint64_t rotaryDim_;
    uint32_t rotaryHalf_;
    uint64_t qLeadingDim_;
    uint64_t kLeadingDim_;
};

template <typename T>
__aicore__ inline void KernelRopeNeoX<T>::Init(
    GM_ADDR position, GM_ADDR query_in, GM_ADDR key_in,
    GM_ADDR cos_sin_cache, GM_ADDR query_out, GM_ADDR key_out,
    const RopeWithSinCosCacheTilingData& tiling,
    uint32_t tId, uint32_t tCnt)
{
    numQHeads_ = tiling.num_q_heads;
    numKVHeads_ = tiling.num_kv_heads;
    headSize_ = tiling.head_size;
    rotaryDim_ = tiling.rotary_dim;
    rotaryHalf_ = static_cast<uint32_t>(rotaryDim_ / 2);
    qLeadingDim_ = tiling.q_leading_dimension;
    kLeadingDim_ = tiling.k_leading_dimension;

    uint64_t tokenIdx = tId;

    if (tId >= tiling.num_tokens) return;

    positionGm_.SetGlobalBuffer((__gm__ uint64_t*)position + tokenIdx);
    queryInGm_.SetGlobalBuffer((__gm__ T*)query_in + tokenIdx * qLeadingDim_);
    keyInGm_.SetGlobalBuffer((__gm__ T*)key_in + tokenIdx * kLeadingDim_);
    cosSinGm_.SetGlobalBuffer((__gm__ T*)cos_sin_cache);
    queryOutGm_.SetGlobalBuffer((__gm__ T*)query_out + tokenIdx * numQHeads_ * headSize_);
    keyOutGm_.SetGlobalBuffer((__gm__ T*)key_out + tokenIdx * numKVHeads_ * headSize_);

    // Allocate UB buffers
    pipe_.InitBuffer(inQueueX_, ROPE_BUFFER_NUM, headSize_ * sizeof(T));
    pipe_.InitBuffer(inQueueCosSin_, ROPE_BUFFER_NUM, rotaryDim_ * sizeof(T));
    pipe_.InitBuffer(outQueue_, ROPE_BUFFER_NUM, headSize_ * sizeof(T));
    pipe_.InitBuffer(xFp32Buf_, headSize_ * sizeof(float));
    pipe_.InitBuffer(cosSinFp32Buf_, rotaryDim_ * sizeof(float));
    pipe_.InitBuffer(outFp32Buf_, headSize_ * sizeof(float));
    pipe_.InitBuffer(tempBuf_, rotaryHalf_ * sizeof(float));
}

template <typename T>
__aicore__ inline void KernelRopeNeoX<T>::Process()
{
    // =========================================================
    // Step 1: Read position and cos/sin cache for this token
    // =========================================================
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t pos = positionGm_.GetValue(0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    // Copy cos/sin from GM to UB via TQue<VECIN>
    {
        LocalTensor<T> cosSinLocal = inQueueCosSin_.AllocTensor<T>();
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = rotaryDim_ * sizeof(T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadParams padParams;
        DataCopyPad(cosSinLocal, cosSinGm_[pos * rotaryDim_], copyParams, padParams);
        inQueueCosSin_.EnQue(cosSinLocal);
    }
    pipe_barrier(PIPE_V);

    // Cast cos/sin to FP32 and keep in TBuf for reuse across all heads
    {
        LocalTensor<T> cosSinLocal = inQueueCosSin_.DeQue<T>();
        LocalTensor<float> cosSinFp32 = cosSinFp32Buf_.Get<float>();
        Cast(cosSinFp32, cosSinLocal, RoundMode::CAST_NONE, rotaryDim_);
        inQueueCosSin_.FreeTensor(cosSinLocal);
    }
    pipe_barrier(PIPE_V);

    // =========================================================
    // Step 2: Process all query heads
    // =========================================================
    for (uint64_t h = 0; h < numQHeads_; h++) {
        // CopyIn: read one query head from GM
        {
            LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = headSize_ * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPadParams padParams;
            DataCopyPad(xLocal, queryInGm_[h * headSize_], copyParams, padParams);
            inQueueX_.EnQue(xLocal);
        }
        pipe_barrier(PIPE_V);

        // Compute: NeoX-style RoPE
        {
            LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            LocalTensor<float> cosSinFp32 = cosSinFp32Buf_.Get<float>();
            LocalTensor<float> outFp32 = outFp32Buf_.Get<float>();
            LocalTensor<float> temp = tempBuf_.Get<float>();

            // Cast input to FP32
            Cast(xFp32, xLocal, RoundMode::CAST_NONE, headSize_);
            inQueueX_.FreeTensor(xLocal);
            pipe_barrier(PIPE_V);

            // NeoX-style RoPE:
            //   out[:half]   = x[:half] * cos - x[half:] * sin
            //   out[half:]   = x[half:] * cos + x[:half] * sin
            Mul(outFp32, xFp32, cosSinFp32, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(temp, xFp32[rotaryHalf_], cosSinFp32[rotaryHalf_], rotaryHalf_);
            pipe_barrier(PIPE_V);
            Sub(outFp32, outFp32, temp, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(outFp32[rotaryHalf_], xFp32[rotaryHalf_], cosSinFp32, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(temp, xFp32, cosSinFp32[rotaryHalf_], rotaryHalf_);
            pipe_barrier(PIPE_V);
            Add(outFp32[rotaryHalf_], outFp32[rotaryHalf_], temp, rotaryHalf_);
            pipe_barrier(PIPE_V);

            if (headSize_ > rotaryDim_) {
                DataCopy(outFp32[rotaryDim_], xFp32[rotaryDim_], headSize_ - rotaryDim_);
                pipe_barrier(PIPE_V);
            }

            // Cast result back to T
            LocalTensor<T> outLocal = outQueue_.AllocTensor<T>();
            Cast(outLocal, outFp32, RoundMode::CAST_RINT, headSize_);
            pipe_barrier(PIPE_V);
            outQueue_.EnQue(outLocal);
        }

        // CopyOut: write one query head to GM
        {
            LocalTensor<T> outLocal = outQueue_.DeQue<T>();
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = headSize_ * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(queryOutGm_[h * headSize_], outLocal, copyParams);
            outQueue_.FreeTensor(outLocal);
        }
        pipe_barrier(PIPE_V);
    }

    // =========================================================
    // Step 3: Process all key heads
    // =========================================================
    for (uint64_t h = 0; h < numKVHeads_; h++) {
        // CopyIn: read one key head from GM
        {
            LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = headSize_ * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPadParams padParams;
            DataCopyPad(xLocal, keyInGm_[h * headSize_], copyParams, padParams);
            inQueueX_.EnQue(xLocal);
        }
        pipe_barrier(PIPE_V);

        // Compute: NeoX-style RoPE (same math as query)
        {
            LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            LocalTensor<float> cosSinFp32 = cosSinFp32Buf_.Get<float>();
            LocalTensor<float> outFp32 = outFp32Buf_.Get<float>();
            LocalTensor<float> temp = tempBuf_.Get<float>();

            Cast(xFp32, xLocal, RoundMode::CAST_NONE, headSize_);
            inQueueX_.FreeTensor(xLocal);
            pipe_barrier(PIPE_V);

            Mul(outFp32, xFp32, cosSinFp32, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(temp, xFp32[rotaryHalf_], cosSinFp32[rotaryHalf_], rotaryHalf_);
            pipe_barrier(PIPE_V);
            Sub(outFp32, outFp32, temp, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(outFp32[rotaryHalf_], xFp32[rotaryHalf_], cosSinFp32, rotaryHalf_);
            pipe_barrier(PIPE_V);
            Mul(temp, xFp32, cosSinFp32[rotaryHalf_], rotaryHalf_);
            pipe_barrier(PIPE_V);
            Add(outFp32[rotaryHalf_], outFp32[rotaryHalf_], temp, rotaryHalf_);
            pipe_barrier(PIPE_V);

            if (headSize_ > rotaryDim_) {
                DataCopy(outFp32[rotaryDim_], xFp32[rotaryDim_], headSize_ - rotaryDim_);
                pipe_barrier(PIPE_V);
            }

            LocalTensor<T> outLocal = outQueue_.AllocTensor<T>();
            Cast(outLocal, outFp32, RoundMode::CAST_RINT, headSize_);
            pipe_barrier(PIPE_V);
            outQueue_.EnQue(outLocal);
        }

        // CopyOut: write one key head to GM
        {
            LocalTensor<T> outLocal = outQueue_.DeQue<T>();
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = headSize_ * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(keyOutGm_[h * headSize_], outLocal, copyParams);
            outQueue_.FreeTensor(outLocal);
        }
        pipe_barrier(PIPE_V);
    }
}

#endif // ROPE_MEGAKERNEL_H
