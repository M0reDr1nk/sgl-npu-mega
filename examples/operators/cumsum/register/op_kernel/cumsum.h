#ifndef CUMSUM_SKLANSKY_H
#define CUMSUM_SKLANSKY_H

#include "kernel_operator.h"
#include "../op_host/cumsum_tiling.h"

using namespace AscendC;

namespace Cumsum {

constexpr uint32_t MAX_REPEAT = 0xfff;
constexpr uint32_t MAX_STRIDE = 0xffffffff;
constexpr uint32_t regBlock = 8;
constexpr uint32_t bufferNum = 2;
constexpr uint32_t queDepth = 2;

constexpr uint32_t USE_SKLANSKY = 1;  // 1: 使用Sklansky, 0: 使用逐行累加

__aicore__ inline void InsertSync(const HardEvent& event)
{
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    switch (event) {
        case HardEvent::V_MTE3:
            SetFlag<HardEvent::V_MTE3>(eventID);
            WaitFlag<HardEvent::V_MTE3>(eventID);
            break;
        case HardEvent::V_MTE2:
            SetFlag<HardEvent::V_MTE2>(eventID);
            WaitFlag<HardEvent::V_MTE2>(eventID);
            break;
        case HardEvent::MTE3_MTE2:
            SetFlag<HardEvent::MTE3_MTE2>(eventID);
            WaitFlag<HardEvent::MTE3_MTE2>(eventID);
            break;
        case HardEvent::MTE2_V:
            SetFlag<HardEvent::MTE2_V>(eventID);
            WaitFlag<HardEvent::MTE2_V>(eventID);
            break;
        case HardEvent::MTE3_V:
            SetFlag<HardEvent::MTE3_V>(eventID);
            WaitFlag<HardEvent::MTE3_V>(eventID);
            break;
        default:
            break;
    }
}

template <typename T>
class KernelCumsumVec {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ mk::operators::CumsumTilingData* tiling,
        uint16_t tId, uint16_t tCnt);

    __aicore__ inline void Process();

private:
    struct CopyPara {
        uint32_t blockCount;
        uint32_t blockLen;
        uint32_t gmGap;
        uint32_t ubGap;
        uint32_t elemPerBlock;
    };

    __aicore__ inline void CumCopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                      CopyPara& copyPara);

    __aicore__ inline void CumCopyOut(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                       CopyPara& copyPara);

    __aicore__ inline void SklanskyCumsum1D(const LocalTensor<T>& inLocal,
                                             const LocalTensor<T>& outLocal,
                                             uint32_t totalLen);

    __aicore__ inline void VecCumsumLineByLine(const LocalTensor<T>& inLocal, 
                                                const LocalTensor<T>& outLocal,
                                                uint32_t rLen, uint32_t raSize);

    TPipe pipe;
    TQue<QuePosition::VECIN, queDepth> inQue;
    TQue<QuePosition::VECOUT, queDepth> outQue;
    GlobalTensor<T> xGm, yGm;

    uint32_t totalElements;
    uint32_t isReverse;
    uint32_t isExclusive;
    uint32_t axis;
    uint32_t dims;
    uint32_t blockRows;
    uint16_t blockIdx;

    uint32_t rLpUnit;
    uint32_t rOffset;
    uint32_t raLpUnit;
    uint32_t laLpUnit;
    uint32_t laOffset;
    uint32_t raLenBA;
};

template <typename T>
__aicore__ inline void KernelCumsumVec<T>::Init(
    GM_ADDR x, GM_ADDR y,
    const __gm__ mk::operators::CumsumTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    totalElements = tiling->totalElements;
    isReverse     = tiling->isReverse;
    isExclusive   = tiling->isExclusive;
    axis          = tiling->axis;
    dims          = tiling->dims;
    blockRows     = tiling->blockRows;
    blockIdx      = tId;

    xGm.SetGlobalBuffer((__gm__ T*)x, totalElements);
    yGm.SetGlobalBuffer((__gm__ T*)y, totalElements);

    rLpUnit = blockRows;
    rOffset = 1;
    raLpUnit = 1;
    laLpUnit = 1;
    laOffset = 1;

    static constexpr uint32_t regElem = GetVecLen() / sizeof(T);
    uint32_t elemPerBlock = regElem / regBlock;
    raLenBA = (raLpUnit + elemPerBlock - 1) / elemPerBlock * elemPerBlock;

    uint32_t tensorSize = rLpUnit * raLenBA;
    pipe.InitBuffer(inQue, bufferNum, tensorSize * sizeof(T));
    pipe.InitBuffer(outQue, bufferNum, tensorSize * sizeof(T));
}

template <typename T>
__aicore__ inline void KernelCumsumVec<T>::Process()
{
    if (blockIdx != 0) {
        return;
    }

    LocalTensor<T> inLocal = inQue.AllocTensor<T>();
    LocalTensor<T> outLocal = outQue.AllocTensor<T>();

    uint32_t rLen = totalElements;
    uint32_t raSize = 1;

    CopyPara copyPara = {
        rLen,                           // blockCount
        raSize,                         // blockLen
        rOffset,                        // gmGap
        raLenBA,                        // ubGap
        (uint32_t)(GetVecLen() / sizeof(T) / regBlock)  // elemPerBlock
    };
    
    CumCopyIn(inLocal, xGm, copyPara);
    InsertSync(HardEvent::MTE2_V);

#if USE_SKLANSKY
    // 二分累加算法
    SklanskyCumsum1D(inLocal, outLocal, rLen);
#else
    VecCumsumLineByLine(inLocal, outLocal, rLen, raSize);
#endif

    InsertSync(HardEvent::V_MTE2);
    InsertSync(HardEvent::V_MTE3);

    CumCopyOut(yGm, outLocal, copyPara);
    InsertSync(HardEvent::MTE3_V);

    inQue.FreeTensor(inLocal);
    outQue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void KernelCumsumVec<T>::CumCopyIn(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                                      CopyPara& copyPara)
{
    uint32_t lenBA = (copyPara.blockLen + copyPara.elemPerBlock - 1) / 
                     copyPara.elemPerBlock * copyPara.elemPerBlock;
    int64_t srcStride = (copyPara.gmGap - copyPara.blockLen) * sizeof(T);
    uint32_t dstStride = (copyPara.ubGap - lenBA) / copyPara.elemPerBlock;

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(copyPara.blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    if (copyPara.blockCount > MAX_REPEAT || srcStride > MAX_STRIDE || srcStride < 0) {
        for (uint32_t i = 0; i < copyPara.blockCount; i++) {
            DataCopyPad(dst[i * copyPara.ubGap], src[i * copyPara.gmGap], 
                       copyParams, padParams);
        }
        return;
    }
    copyParams.blockCount = (uint16_t)copyPara.blockCount;
    copyParams.srcStride = (uint32_t)srcStride;
    copyParams.dstStride = dstStride;
    DataCopyPad(dst, src, copyParams, padParams);
}

template <typename T>
__aicore__ inline void KernelCumsumVec<T>::CumCopyOut(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                                       CopyPara& copyPara)
{
    uint32_t lenBA = (copyPara.blockLen + copyPara.elemPerBlock - 1) / 
                     copyPara.elemPerBlock * copyPara.elemPerBlock;
    uint32_t srcStride = (copyPara.ubGap - lenBA) / copyPara.elemPerBlock;
    int64_t dstStride = (copyPara.gmGap - copyPara.blockLen) * sizeof(T);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(copyPara.blockLen * sizeof(T)), 0, 0, 0};

    if (copyPara.blockCount > MAX_REPEAT || dstStride > MAX_STRIDE || dstStride < 0) {
        for (uint32_t i = 0; i < copyPara.blockCount; i++) {
            DataCopyPad(dst[i * copyPara.gmGap], src[i * copyPara.ubGap], copyParams);
        }
        return;
    }
    copyParams.blockCount = (uint16_t)copyPara.blockCount;
    copyParams.srcStride = srcStride;
    copyParams.dstStride = (uint32_t)dstStride;
    DataCopyPad(dst, src, copyParams);
}

// Sklansky 二分累加算法
template <typename T>
__aicore__ inline void KernelCumsumVec<T>::SklanskyCumsum1D(const LocalTensor<T>& inLocal,
                                                              const LocalTensor<T>& outLocal,
                                                              uint32_t totalLen)
{
    constexpr uint32_t VEC_ELEM = 256 / sizeof(T);  // int64: 32, int32: 64
    const uint32_t numVec = (totalLen + VEC_ELEM - 1) / VEC_ELEM;
    const uint32_t lastVecElem = totalLen - (numVec - 1) * VEC_ELEM;

    __local_mem__ T* srcPtr = (__local_mem__ T*)inLocal.GetPhyAddr();
    __local_mem__ T* dstPtr = (__local_mem__ T*)outLocal.GetPhyAddr();

    for (uint32_t vecIdx = 0; vecIdx < numVec; vecIdx++) {
        uint32_t offset = vecIdx * VEC_ELEM;
        uint32_t elemCount = (vecIdx == numVec - 1) ? lastVecElem : VEC_ELEM;
        
        DataCopy(outLocal[offset], inLocal[offset], elemCount);
    }

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<T> regA, regB;
        MicroAPI::MaskReg mask;
        
        for (uint16_t stride = 1; stride < (uint16_t)totalLen; stride *= 2) {
            for (uint16_t i = 0; i + stride < (uint16_t)totalLen; i += 2 * stride) {
                uint16_t srcVecIdx = i / VEC_ELEM;
                uint16_t srcElemIdx = i % VEC_ELEM;
                uint16_t dstVecIdx = (i + stride) / VEC_ELEM;
                uint16_t dstElemIdx = (i + stride) % VEC_ELEM;
                
                uint16_t processLen = stride;
                uint16_t remainingLen = (uint16_t)(totalLen - i - stride);
                if (processLen > remainingLen) {
                    processLen = remainingLen;
                }
                
                if (srcVecIdx == dstVecIdx && dstElemIdx + processLen <= VEC_ELEM) {
                    uint32_t maskValue = processLen;
                    mask = MicroAPI::UpdateMask<T>(maskValue);
                    MicroAPI::DataCopy(regA, dstPtr + srcVecIdx * VEC_ELEM + srcElemIdx);
                    MicroAPI::DataCopy(regB, dstPtr + dstVecIdx * VEC_ELEM + dstElemIdx);
                    MicroAPI::Add(regB, regB, regA, mask);
                    MicroAPI::DataCopy(dstPtr + dstVecIdx * VEC_ELEM + dstElemIdx, regB, mask);
                } else {
                    uint16_t remaining = processLen;
                    uint16_t curSrcVec = srcVecIdx;
                    uint16_t curSrcElem = srcElemIdx;
                    uint16_t curDstVec = dstVecIdx;
                    uint16_t curDstElem = dstElemIdx;
                    
                    while (remaining > 0) {
                        uint16_t maxElem = curSrcElem;
                        if (curDstElem > maxElem) {
                            maxElem = curDstElem;
                        }
                        uint16_t curLen = VEC_ELEM - maxElem;
                        if (curLen > remaining) {
                            curLen = remaining;
                        }
                        
                        uint32_t maskValue = curLen;
                        mask = MicroAPI::UpdateMask<T>(maskValue);
                        MicroAPI::DataCopy(regA, dstPtr + curSrcVec * VEC_ELEM + curSrcElem);
                        MicroAPI::DataCopy(regB, dstPtr + curDstVec * VEC_ELEM + curDstElem);
                        MicroAPI::Add(regB, regB, regA, mask);
                        MicroAPI::DataCopy(dstPtr + curDstVec * VEC_ELEM + curDstElem, regB, mask);
                        
                        remaining -= curLen;
                        if (curSrcElem + curLen >= VEC_ELEM) {
                            curSrcVec++;
                            curSrcElem = 0;
                        } else {
                            curSrcElem += curLen;
                        }
                        if (curDstElem + curLen >= VEC_ELEM) {
                            curDstVec++;
                            curDstElem = 0;
                        } else {
                            curDstElem += curLen;
                        }
                    }
                }
            }
        }
    }

    if (isExclusive) {
        for (int32_t i = (int32_t)totalLen - 1; i > 0; i--) {
            outLocal.SetValue(i, outLocal.GetValue(i - 1));
        }
        outLocal.SetValue(0, (T)0);
    }
    
    if (isReverse) {
        for (uint32_t i = 0; i < totalLen / 2; i++) {
            T temp = outLocal.GetValue(i);
            outLocal.SetValue(i, outLocal.GetValue(totalLen - 1 - i));
            outLocal.SetValue(totalLen - 1 - i, temp);
        }
    }
}

template <typename T>
__aicore__ inline void KernelCumsumVec<T>::VecCumsumLineByLine(const LocalTensor<T>& inLocal, 
                                                                const LocalTensor<T>& outLocal,
                                                                uint32_t rLen, uint32_t raSize)
{
    static constexpr uint32_t regElem = GetVecLen() / sizeof(T);
    
    uint32_t actualRASize = raSize;

    __local_mem__ T* srcPtr = (__local_mem__ T*)inLocal.GetPhyAddr();
    __local_mem__ T* dstPtr = (__local_mem__ T*)outLocal.GetPhyAddr();

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<T> xSrc;
        MicroAPI::RegTensor<T> yDst;
        uint32_t maskValue = actualRASize;
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<T>(maskValue);

        MicroAPI::Duplicate(yDst, (T)0);

        if (!isReverse) {
            if (isExclusive) {
                MicroAPI::DataCopy(xSrc, srcPtr + 0 * raLenBA);
                MicroAPI::DataCopy(dstPtr + 0 * raLenBA, yDst, mask);
                
                for (uint16_t rIdx = 1; rIdx < (uint16_t)rLen; rIdx++) {
                    MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                    MicroAPI::Add(yDst, yDst, xSrc, mask);
                    MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                }
            } else {
                for (uint16_t rIdx = 0; rIdx < (uint16_t)rLen; rIdx++) {
                    MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                    MicroAPI::Add(yDst, yDst, xSrc, mask);
                    MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                }
            }
        } else {
            if (isExclusive) {
                MicroAPI::DataCopy(xSrc, srcPtr + (rLen - 1) * raLenBA);
                MicroAPI::DataCopy(dstPtr + (rLen - 1) * raLenBA, yDst, mask);
                
                for (int16_t rIdx = (int16_t)rLen - 2; rIdx >= 0; rIdx--) {
                    MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                    MicroAPI::Add(yDst, yDst, xSrc, mask);
                    MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                }
            } else {
                for (int16_t rIdx = (int16_t)rLen - 1; rIdx >= 0; rIdx--) {
                    MicroAPI::DataCopy(xSrc, srcPtr + rIdx * raLenBA);
                    MicroAPI::Add(yDst, yDst, xSrc, mask);
                    MicroAPI::DataCopy(dstPtr + rIdx * raLenBA, yDst, mask);
                }
            }
        }
    }
}

} // namespace Cumsum

#endif // CUMSUM_SKLANSKY_H