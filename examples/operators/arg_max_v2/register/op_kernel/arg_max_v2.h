#ifndef ARG_MAX_V2_H
#define ARG_MAX_V2_H

#include "kernel_operator.h"
#include "../op_host/arg_max_v2_tiling.h"

using namespace AscendC;

constexpr uint32_t BLOCK_ELEMENTS = 16384;
constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
struct NegInfTraits;

template <>
struct NegInfTraits<float> {
    static constexpr float value() { return -3.402823466e+38F; }
};

template <>
struct NegInfTraits<half> {
    static constexpr half value() { return static_cast<half>(-65504.0); }
};

template <>
struct NegInfTraits<bfloat16_t> {
    static constexpr bfloat16_t value() { return static_cast<bfloat16_t>(-3.402823466e+38F); }
};

union FloatUint32 {
    float f;
    uint32_t u;
};

union HalfUint16 {
    half f;
    uint16_t u;
};

template <typename T>
class KernelArgMaxV2 {
public:
    __aicore__ inline void Init(__gm__ const T* logits, __gm__ int32_t* tokenIds,
                                const ArgMaxV2OpArgs& tilingData, uint16_t tId, uint16_t tCnt)
    {
        batch_ = tilingData.batch;
        vocabSize_ = tilingData.vocabSize;
        strideBatch_ = tilingData.strideBatch;
        tId_ = tId;
        tCnt_ = tCnt;

        logitsGm_.SetGlobalBuffer((__gm__ T*)logits, batch_ * strideBatch_);
        tokenIdsGm_.SetGlobalBuffer((__gm__ int32_t*)tokenIds, batch_);

        pipe_.InitBuffer(inQueue_, BUFFER_NUM, BLOCK_ELEMENTS * sizeof(T));
        pipe_.InitBuffer(ubWorkBuffer_, 1024 * sizeof(T));
        pipe_.InitBuffer(ubOutBuffer_, 16 * sizeof(T));
        pipe_.InitBuffer(ubWriteBuffer_, sizeof(int32_t));
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void Process()
    {
        // tCnt_ = 该算子本次下发的 tile 总数 (ops[opId].totalTiles)。
        // - tCnt_ <= 1: 只有一个 tile, 本核顺序处理整批所有行, 保证任何调度都覆盖全批;
        // - 否则: 每行一个 tile (tiling TileSize{{1}} 对 1D [batch] 输出产生 batch 个 tile),
        //   本核只处理 tileId 对应的一行 (row = tileId)。
        if (tCnt_ <= 1) {
            for (uint64_t r = 0; r < batch_; ++r) {
                ProcessOneRow(r);
            }
        } else {
            uint64_t row = static_cast<uint64_t>(tId_);
            if (row < batch_) {
                ProcessOneRow(row);
            }
        }
    }

    __aicore__ inline void ProcessOneRow(uint64_t row)
    {
        uint64_t baseOffset = row * strideBatch_;
        uint64_t loopCount = (vocabSize_ + BLOCK_ELEMENTS - 1) / BLOCK_ELEMENTS;
        if (loopCount == 0) return;

        T globalMaxVal = NegInfTraits<T>::value();
        uint64_t globalMaxIdx = 0;

        LocalTensor<T> inBuf0 = inQueue_.AllocTensor<T>();
        LocalTensor<T> inBuf1 = inQueue_.AllocTensor<T>();
        LocalTensor<T> sharedWorkBuf = ubWorkBuffer_.Get<T>();
        LocalTensor<T> staticOutBuf = ubOutBuffer_.Get<T>();

        uint64_t offset0 = baseOffset;
        uint32_t len0 = static_cast<uint32_t>(vocabSize_ > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_);
        CopyWithPad(inBuf0, logitsGm_, len0, offset0);
        
        if (loopCount == 1) {
            pipe_barrier(PIPE_ALL);
            T maxVal;
            uint64_t maxIdx;
            ProcessBlock(inBuf0, len0, 0, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
            if (IsGreater(maxVal, globalMaxVal)) {
                globalMaxVal = maxVal;
                globalMaxIdx = maxIdx;
            }
            inQueue_.FreeTensor(inBuf0);
            inQueue_.FreeTensor(inBuf1);
            
            LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
            writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
            pipe_barrier(PIPE_ALL);
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = sizeof(int32_t); 
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
            pipe_barrier(PIPE_ALL);
            return;
        }
        
        uint64_t offset1 = baseOffset + BLOCK_ELEMENTS;
        uint64_t remain1 = vocabSize_ - BLOCK_ELEMENTS;
        uint32_t len1 = static_cast<uint32_t>(remain1 > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : remain1);
        CopyWithPad(inBuf1, logitsGm_, len1, offset1);
        
        pipe_barrier(PIPE_ALL);
        {
            T maxVal;
            uint64_t maxIdx;
            ProcessBlock(inBuf0, len0, 0, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
            if (IsGreater(maxVal, globalMaxVal)) {
                globalMaxVal = maxVal;
                globalMaxIdx = maxIdx;
            }
        }
        
        uint64_t runningBlockBaseIdx = BLOCK_ELEMENTS;
        for (uint64_t i = 1; i < loopCount - 1; i++) {
            uint64_t nextOffset = baseOffset + (i + 1) * BLOCK_ELEMENTS;
            uint64_t nextRemain = vocabSize_ - (i + 1) * BLOCK_ELEMENTS;
            uint32_t nextLen = static_cast<uint32_t>(nextRemain > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : nextRemain);
            uint32_t nextAlignedLen = (nextLen + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
            
            DataCopy(inBuf0, logitsGm_[nextOffset], nextAlignedLen);
            if (nextAlignedLen > nextLen) {
                Duplicate(inBuf0[nextLen], NegInfTraits<T>::value(), nextAlignedLen - nextLen);
            }
            
            pipe_barrier(PIPE_ALL);
            {
                T maxVal;
                uint64_t maxIdx;
                ProcessBlock(inBuf1, len1, runningBlockBaseIdx, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
                if (IsGreater(maxVal, globalMaxVal)) {
                    globalMaxVal = maxVal;
                    globalMaxIdx = maxIdx;
                }
            }
            
            LocalTensor<T> tempIn = inBuf0;
            inBuf0 = inBuf1;
            inBuf1 = tempIn;
            
            runningBlockBaseIdx += BLOCK_ELEMENTS;
            len1 = nextLen;
        }
        
        pipe_barrier(PIPE_ALL);
        {
            T maxVal;
            uint64_t maxIdx;
            uint64_t lastOffset = (loopCount - 1) * BLOCK_ELEMENTS;
            uint32_t lastLen = static_cast<uint32_t>(vocabSize_ - lastOffset);
            ProcessBlock(inBuf1, lastLen, lastOffset, maxVal, maxIdx, sharedWorkBuf, staticOutBuf);
            if (IsGreater(maxVal, globalMaxVal)) {
                globalMaxVal = maxVal;
                globalMaxIdx = maxIdx;
            }
        }
        
        inQueue_.FreeTensor(inBuf0);
        inQueue_.FreeTensor(inBuf1);

        LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
        writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
        pipe_barrier(PIPE_ALL);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = sizeof(int32_t); 
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
        pipe_barrier(PIPE_ALL);
    }

private:
    static constexpr uint32_t ALIGN_ELEMS = (sizeof(T) == 2) ? 16 : 8;

    __aicore__ inline void ProcessBlock(const LocalTensor<T>& inBuf, 
                                        uint32_t len,
                                        uint64_t blockBaseIdx,
                                        T& maxVal,
                                        uint64_t& maxIdx,
                                        LocalTensor<T>& sharedTmpBuffer,
                                        LocalTensor<T>& dstLocal)
    {
        if (len == 0) {
            maxVal = NegInfTraits<T>::value();
            maxIdx = 0;
            return;
        }
        
        ReduceMax<T>(dstLocal, inBuf, sharedTmpBuffer, len, true);
        pipe_barrier(PIPE_ALL);
        
        maxVal = dstLocal.GetValue(0);
        
        uint32_t idxUint;
        if constexpr (std::is_same<T, float>::value) {
            FloatUint32 idxConvert;
            idxConvert.f = dstLocal.GetValue(1);
            idxUint = idxConvert.u;
        } else if constexpr (std::is_same<T, half>::value) {
            HalfUint16 idxConvert;
            idxConvert.f = dstLocal.GetValue(1);
            idxUint = static_cast<uint32_t>(idxConvert.u);
        }
        maxIdx = blockBaseIdx + idxUint;
    }

    __aicore__ inline void CopyWithPad(const LocalTensor<T>& dst,
                                       const GlobalTensor<T>& src,
                                       uint32_t len,
                                       uint64_t offset)
    {
        uint32_t alignedLen = (len + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
        
        DataCopy(dst, src[offset], alignedLen);
        if (alignedLen > len) {
            T negInf = NegInfTraits<T>::value();
            Duplicate(dst[len], negInf, alignedLen - len);
        }
    }

    __aicore__ inline bool IsGreater(T a, T b)
    {
        return a > b;
    }

    GlobalTensor<T> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
    
    uint64_t batch_;
    uint64_t vocabSize_;
    uint64_t strideBatch_;
    uint16_t tId_;
    uint16_t tCnt_;

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue_;
    TBuf<TPosition::VECIN> ubWorkBuffer_;
    TBuf<TPosition::VECIN> ubOutBuffer_;
    TBuf<TPosition::VECIN> ubWriteBuffer_;
};

template <>
__aicore__ inline bool KernelArgMaxV2<half>::IsGreater(half a, half b) {
    return static_cast<float>(a) > static_cast<float>(b);
}

template <>
class KernelArgMaxV2<bfloat16_t> {
public:
    __aicore__ inline void Init(__gm__ const bfloat16_t* logits, __gm__ int32_t* tokenIds,
                                const ArgMaxV2OpArgs& tilingData, uint16_t tId, uint16_t tCnt)
    {
        batch_ = tilingData.batch;
        vocabSize_ = tilingData.vocabSize;
        strideBatch_ = tilingData.strideBatch;
        tId_ = tId;
        tCnt_ = tCnt;

        logitsGm_.SetGlobalBuffer((__gm__ bfloat16_t*)logits, batch_ * strideBatch_);
        tokenIdsGm_.SetGlobalBuffer((__gm__ int32_t*)tokenIds, batch_);

        pipe_.InitBuffer(inQueueBf16_, 2, BLOCK_ELEMENTS * sizeof(bfloat16_t));
        pipe_.InitBuffer(inQueueFp32_, 2, BLOCK_ELEMENTS * sizeof(float));
        pipe_.InitBuffer(ubWorkBuffer_, 1024 * sizeof(float));
        pipe_.InitBuffer(ubOutBuffer_, 16 * sizeof(float));
        pipe_.InitBuffer(ubWriteBuffer_, sizeof(int32_t));
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void Process()
    {
        // 同普通模板: tCnt_ <= 1 时本核处理整批, 否则只处理 tileId 对应的一行。
        if (tCnt_ <= 1) {
            for (uint64_t r = 0; r < batch_; ++r) {
                ProcessOneRow(r);
            }
        } else {
            uint64_t row = static_cast<uint64_t>(tId_);
            if (row < batch_) {
                ProcessOneRow(row);
            }
        }
    }

    __aicore__ inline void ProcessOneRow(uint64_t row)
    {
        uint64_t baseOffset = row * strideBatch_;
        uint64_t loopCount = (vocabSize_ + BLOCK_ELEMENTS - 1) / BLOCK_ELEMENTS;
        if (loopCount == 0) return;

        float globalMaxVal = -3.402823466e+38F;
        uint64_t globalMaxIdx = 0;

        LocalTensor<bfloat16_t> bf16Buf0 = inQueueBf16_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> bf16Buf1 = inQueueBf16_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Buf0 = inQueueFp32_.AllocTensor<float>();
        LocalTensor<float> fp32Buf1 = inQueueFp32_.AllocTensor<float>();
        LocalTensor<float> sharedWorkBuf = ubWorkBuffer_.Get<float>();
        LocalTensor<float> staticOutBuf = ubOutBuffer_.Get<float>();

        uint64_t offset0 = baseOffset;
        uint32_t len0 = static_cast<uint32_t>(vocabSize_ > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_);
        uint32_t alignedLen0 = (len0 + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
        
        DataCopy(bf16Buf0, logitsGm_[offset0], alignedLen0);
        pipe_barrier(PIPE_ALL);
        
        Cast(fp32Buf0, bf16Buf0, RoundMode::CAST_NONE, len0);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = len0; j < alignedLen0; j++) {
            fp32Buf0.SetValue(j, -3.402823466e+38F);
        }
        
        if (loopCount == 1) {
            pipe_barrier(PIPE_ALL);
            ReduceMax<float>(staticOutBuf, fp32Buf0, sharedWorkBuf, len0, true);
            pipe_barrier(PIPE_ALL);
            
            float fMaxVal = staticOutBuf.GetValue(0);
            float fIdx = staticOutBuf.GetValue(1);
            uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
            
            inQueueBf16_.FreeTensor(bf16Buf0);
            inQueueBf16_.FreeTensor(bf16Buf1);
            inQueueFp32_.FreeTensor(fp32Buf0);
            inQueueFp32_.FreeTensor(fp32Buf1);
            
            int32_t result = (fMaxVal > globalMaxVal && idxUint < len0) ? static_cast<int32_t>(idxUint) : 0;
            LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
            writeBuf.SetValue(0, result);
            pipe_barrier(PIPE_ALL);
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = sizeof(int32_t);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
            pipe_barrier(PIPE_ALL);
            return;
        }
        
        uint64_t offset1 = baseOffset + BLOCK_ELEMENTS;
        uint32_t len1 = static_cast<uint32_t>(vocabSize_ - BLOCK_ELEMENTS > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_ - BLOCK_ELEMENTS);
        uint32_t alignedLen1 = (len1 + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
        
        DataCopy(bf16Buf1, logitsGm_[offset1], alignedLen1);
        pipe_barrier(PIPE_ALL);
        
        Cast(fp32Buf1, bf16Buf1, RoundMode::CAST_NONE, len1);
        pipe_barrier(PIPE_ALL);
        for (uint32_t j = len1; j < alignedLen1; j++) {
            fp32Buf1.SetValue(j, -3.402823466e+38F);
        }
        
        pipe_barrier(PIPE_ALL);
        {
            ReduceMax<float>(staticOutBuf, fp32Buf0, sharedWorkBuf, len0, true);
            pipe_barrier(PIPE_ALL);
            
            float fMaxVal = staticOutBuf.GetValue(0);
            float fIdx = staticOutBuf.GetValue(1);
            uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
            if (fMaxVal > globalMaxVal && idxUint < len0) {
                globalMaxVal = fMaxVal;
                globalMaxIdx = idxUint;
            }
        }
        
        uint64_t runningBlockBaseIdx = BLOCK_ELEMENTS;
        for (uint64_t i = 1; i < loopCount - 1; i++) {
            uint64_t nextOffset = baseOffset + (i + 1) * BLOCK_ELEMENTS;
            uint32_t nextLen = static_cast<uint32_t>(vocabSize_ - (i + 1) * BLOCK_ELEMENTS > BLOCK_ELEMENTS ? BLOCK_ELEMENTS : vocabSize_ - (i + 1) * BLOCK_ELEMENTS);
            uint32_t nextAlignedLen = (nextLen + ALIGN_ELEMS - 1) & ~(ALIGN_ELEMS - 1);
            
            DataCopy(bf16Buf0, logitsGm_[nextOffset], nextAlignedLen);
            pipe_barrier(PIPE_ALL);
            
            Cast(fp32Buf0, bf16Buf0, RoundMode::CAST_NONE, nextLen);
            pipe_barrier(PIPE_ALL);
            for (uint32_t j = nextLen; j < nextAlignedLen; j++) {
                fp32Buf0.SetValue(j, -3.402823466e+38F);
            }
            
            pipe_barrier(PIPE_ALL);
            {
                ReduceMax<float>(staticOutBuf, fp32Buf1, sharedWorkBuf, len1, true);
                pipe_barrier(PIPE_ALL);
                
                float fMaxVal = staticOutBuf.GetValue(0);
                float fIdx = staticOutBuf.GetValue(1);
                uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
                if (fMaxVal > globalMaxVal && idxUint < len1) {
                    globalMaxVal = fMaxVal;
                    globalMaxIdx = runningBlockBaseIdx + idxUint;
                }
            }
            
            LocalTensor<float> tempFp32 = fp32Buf0;
            fp32Buf0 = fp32Buf1;
            fp32Buf1 = tempFp32;
            LocalTensor<bfloat16_t> tempBf16 = bf16Buf0;
            bf16Buf0 = bf16Buf1;
            bf16Buf1 = tempBf16;
            
            runningBlockBaseIdx += BLOCK_ELEMENTS;
            len1 = nextLen;
        }
        
        pipe_barrier(PIPE_ALL);
        {
            ReduceMax<float>(staticOutBuf, fp32Buf1, sharedWorkBuf, len1, true);
            pipe_barrier(PIPE_ALL);
            
            float fMaxVal = staticOutBuf.GetValue(0);
            float fIdx = staticOutBuf.GetValue(1);
            uint32_t idxUint = *reinterpret_cast<uint32_t*>(&fIdx);
            if (fMaxVal > globalMaxVal && idxUint < len1) {
                globalMaxVal = fMaxVal;
                globalMaxIdx = runningBlockBaseIdx + idxUint;
            }
        }
        
        inQueueBf16_.FreeTensor(bf16Buf0);
        inQueueBf16_.FreeTensor(bf16Buf1);
        inQueueFp32_.FreeTensor(fp32Buf0);
        inQueueFp32_.FreeTensor(fp32Buf1);
        
        LocalTensor<int32_t> writeBuf = ubWriteBuffer_.Get<int32_t>();
        writeBuf.SetValue(0, static_cast<int32_t>(globalMaxIdx));
        pipe_barrier(PIPE_ALL);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = sizeof(int32_t);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(tokenIdsGm_[row], writeBuf, copyParams);
        pipe_barrier(PIPE_ALL);
    }

private:
    static constexpr uint32_t ALIGN_ELEMS = 16;

    GlobalTensor<bfloat16_t> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
    
    uint64_t batch_;
    uint64_t vocabSize_;
    uint64_t strideBatch_;
    uint16_t tId_;
    uint16_t tCnt_;

    TPipe pipe_;
    TQue<TPosition::VECIN, 2> inQueueBf16_;
    TQue<TPosition::VECIN, 2> inQueueFp32_;
    TBuf<TPosition::VECIN> ubWorkBuffer_;
    TBuf<TPosition::VECIN> ubOutBuffer_;
    TBuf<TPosition::VECIN> ubWriteBuffer_;
};

#endif // ARG_MAX_V2_H