#ifndef LAYER_NORM_V4_TWO_PASS_PERF_H
#define LAYER_NORM_V4_TWO_PASS_PERF_H

#include "layer_norm_v4_regbase_common.h"
#include "../norm_common/reduce_common_regbase.h"

namespace LayerNormV4 {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T, typename U, typename M>
class LayerNormV4RegbaseTwoPassPerf {
public:
    __aicore__ inline LayerNormV4RegbaseTwoPassPerf(const LayerNormV4TilingDataRegBaseTwoPassPerf* tilingData,
                                                    TPipe* pipe, uint16_t blockIdx, uint16_t blockNum)
    {
        pipe_ = pipe;
        tl_ = tilingData;
        blockIdx_ = blockIdx;
        blockNum_ = blockNum;
        hasGamma_ = (tilingData->nullptrGamma == 0);
        hasBeta_ = (tilingData->nullptrBeta == 0);
        hasBf16Weights_ = !std::is_same<U, float>::value;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd)
    {
        // copy in gamma and beta
        gammaGm_.SetGlobalBuffer((__gm__ U*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ U*)beta);
        pipe_->InitBuffer(gammaBetaQueue_, 1, tl_->rAlign * NUM_TWO * sizeof(U));

        int64_t meanBlockOffset = blockIdx_ * tl_->aBlockFactor;
        int64_t xBlockOffset = meanBlockOffset * tl_->r;
        xGm_.SetGlobalBuffer((__gm__ T*)x + xBlockOffset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + xBlockOffset);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean + meanBlockOffset);
        rstdGm_.SetGlobalBuffer((__gm__ M*)rstd + meanBlockOffset);

        pipe_->InitBuffer(meanQueue_, DOUBLE_BUFFER, tl_->aUbFactorAlignB32 * sizeof(float));
        pipe_->InitBuffer(rstdQueue_, DOUBLE_BUFFER, tl_->aUbFactorAlignB32 * sizeof(float));

        elemNum_ = tl_->aUbFactor * tl_->rAlign;
        pipe_->InitBuffer(xQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        
        if (hasBf16Weights_) {
            pipe_->InitBuffer(weightF32Queue_, 1, tl_->rAlign * NUM_TWO * sizeof(float));
        }
        
        pipe_->InitBuffer(tmpBuf, elemNum_ * sizeof(float) + NUM_TWO * GetVecLen() * NUM_TWO);
    }

    __aicore__ inline void Process()
    {
        CopyInGammaBeta();
        gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();
        
        if (hasBf16Weights_) {
            PreConvertWeights();
        }
        
        int64_t ubLoopNum = blockIdx_ == blockNum_ - 1 ? tl_->tailBlockUbLoops : tl_->formerBlockUbLoops;
        int64_t tailA = blockIdx_ == blockNum_ - 1 ?
                            tl_->a - tl_->aBlockFactor * (blockNum_ - 1) -
                                (tl_->tailBlockUbLoops - 1) * tl_->aUbFactor :
                            tl_->aBlockFactor - (tl_->formerBlockUbLoops - 1) * tl_->aUbFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->aUbFactor;
            int64_t aOffset = ubLoopIdx * tl_->aUbFactor;
            int64_t offset = aOffset * tl_->r;
            CopyInX(offset, currentA);
            Caculate(aOffset, currentA);
            CopyOutY(offset, currentA);
        }

        gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
        if (hasBf16Weights_) {
            weightF32Queue_.FreeTensor(weightF32InUb_);
        }
    }

private:
    // 预转换 BF16/FP16 权重为 F32
    __aicore__ inline void PreConvertWeights()
    {
        if constexpr (!std::is_same<U, float>::value) {
            LocalTensor<float> weightF32Ub = weightF32Queue_.AllocTensor<float>();
            __ubuf__ U* weightOrigAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
            __ubuf__ float* weightF32Addr = (__ubuf__ float*)weightF32Ub.GetPhyAddr();
            
            uint16_t loopCount = (tl_->rAlign + VL_B32 - 1) / VL_B32;
            
            __VEC_SCOPE__
            {
                RegTensor<float> weightF32;
                RegTensor<U> weightOrig;
                MaskReg pregLoop;
                
                for (uint16_t i = 0; i < loopCount; i++) {
                    uint32_t sreg = tl_->rAlign;
                    pregLoop = UpdateMask<float>(sreg);
                    
                    if (hasGamma_) {
                        DataCopy<U, LoadDist::DIST_UNPACK_B16>(weightOrig, weightOrigAddr + i * VL_B32);
                        Cast<float, U, castTraitB162B32>(weightF32, weightOrig, pregLoop);
                        DataCopy(weightF32Addr + i * VL_B32, weightF32, pregLoop);
                    }
                    
                    if (hasBeta_) {
                        DataCopy<U, LoadDist::DIST_UNPACK_B16>(weightOrig, 
                            weightOrigAddr + tl_->rAlign + i * VL_B32);
                        Cast<float, U, castTraitB162B32>(weightF32, weightOrig, pregLoop);
                        DataCopy(weightF32Addr + tl_->rAlign + i * VL_B32, weightF32, pregLoop);
                    }
                }
            }
            
            weightF32Queue_.EnQue(weightF32Ub);
            weightF32InUb_ = weightF32Queue_.DeQue<float>();
        }
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        DataCopyPadExtParams<U> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = tl_->r * sizeof(U);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        gammaBetaInUb_ = gammaBetaQueue_.AllocTensor<U>();
        if (hasGamma_) {
            DataCopyPad(gammaBetaInUb_, gammaGm_, copyInParams, dataCopyPadExtParams);
        }
        if (hasBeta_) {
            DataCopyPad(gammaBetaInUb_[tl_->rAlign], betaGm_, copyInParams, dataCopyPadExtParams);
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (tl_->r != tl_->rAlign);
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentANum;
        copyInParams.blockLen = tl_->r * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(xInUb, xGm_[offset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xInUb);
    }

    __aicore__ inline void Caculate(int64_t aOffset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        LocalTensor<float> meanOutUb = meanQueue_.AllocTensor<float>();
        LocalTensor<float> rstdOutUb = rstdQueue_.AllocTensor<float>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ float* meanOutUbAddr = (__ubuf__ float*)meanOutUb.GetPhyAddr();
        __ubuf__ float* rstdOutUbAddr = (__ubuf__ float*)rstdOutUb.GetPhyAddr();
        __ubuf__ float* xSubMeanUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateMeanVarRCommon<NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                                             currentANum);
        }
        meanQueue_.EnQue(meanOutUb);
        CopyOutMean(aOffset, currentANum);
        meanQueue_.FreeTensor(meanOutUb);
        float epsilonLocal = tl_->epsilon;
        NormCommon::ComputeRstdNewtonRaphson<false>(rstdOutUbAddr, rstdOutUbAddr, static_cast<uint32_t>(currentANum),
                                                    epsilonLocal, 1.0f, VL_B32);
        rstdQueue_.EnQue(rstdOutUb);
        CopyOutRstd(aOffset, currentANum);

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();
        
        if constexpr (std::is_same<U, float>::value) {
            __ubuf__ U* gammaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
            __ubuf__ U* betaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAlign;
            
            if (hasGamma_ && hasBeta_) {
                CalculateNormalizeVF<true, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, 
                                                 rstdOutUbAddr, currentANum);
            } else if (!hasGamma_ && hasBeta_) {
                CalculateNormalizeVF<false, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, 
                                                  rstdOutUbAddr, currentANum);
            } else if (hasGamma_ && !hasBeta_) {
                CalculateNormalizeVF<true, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, 
                                                  rstdOutUbAddr, currentANum);
            } else {
                CalculateNormalizeVF<false, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, 
                                                   rstdOutUbAddr, currentANum);
            }
        } else {
            __ubuf__ float* gammaF32Addr = (__ubuf__ float*)weightF32InUb_.GetPhyAddr();
            __ubuf__ float* betaF32Addr = (__ubuf__ float*)weightF32InUb_.GetPhyAddr() + tl_->rAlign;
            
            if (hasGamma_ && hasBeta_) {
                CalculateNormalizeVFF32<true, true>(xSubMeanUbAddr, betaF32Addr, gammaF32Addr, yOutUbAddr, 
                                                    rstdOutUbAddr, currentANum);
            } else if (!hasGamma_ && hasBeta_) {
                CalculateNormalizeVFF32<false, true>(xSubMeanUbAddr, betaF32Addr, gammaF32Addr, yOutUbAddr, 
                                                     rstdOutUbAddr, currentANum);
            } else if (hasGamma_ && !hasBeta_) {
                CalculateNormalizeVFF32<true, false>(xSubMeanUbAddr, betaF32Addr, gammaF32Addr, yOutUbAddr, 
                                                     rstdOutUbAddr, currentANum);
            } else {
                CalculateNormalizeVFF32<false, false>(xSubMeanUbAddr, betaF32Addr, gammaF32Addr, yOutUbAddr, 
                                                      rstdOutUbAddr, currentANum);
            }
        }
        
        xQueue_.FreeTensor(xInUb);
        rstdQueue_.FreeTensor(rstdOutUb);
        yQueue_.EnQue(yOutUb);
    }

    __aicore__ inline void CalculateMeanVarRLessThanVL(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                       __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                       uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> meanSum;
            RegTensor<float> mean;
            RegTensor<float> meanDup;
            RegTensor<float> xMeanSub;
            RegTensor<float> square;
            RegTensor<float> varSum;
            RegTensor<float> var;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            uint32_t sreg0 = reduceNum;
            MaskReg pregLoop = UpdateMask<float>(sreg0);
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadRegForDtype(xInUb, x, pregLoop, (a * aStride));
                Muls(meanSum, x, n, pregLoop);
                Reduce<ReduceType::SUM>(mean, meanSum, pregLoop);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

                Duplicate(meanDup, mean, pregFull);
                Sub(xMeanSub, x, meanDup, pregLoop);
                StoreRegForDtype(xSubMeanUb, xMeanSub, pregLoop, (a * aStride));
                Mul(square, xMeanSub, xMeanSub, pregLoop);
                Muls(varSum, square, n, pregLoop);
                Reduce<ReduceType::SUM>(var, varSum, pregLoop);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateMeanVarRLessThanTwoVL(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                          __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                          uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;
        uint32_t aTail = reduceNum - VL_B32;

        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> meanSum1;
            RegTensor<float> meanSum2;
            RegTensor<float> meanSum;
            RegTensor<float> mean;
            RegTensor<float> meanDup;
            RegTensor<float> xMeanSub1;
            RegTensor<float> xMeanSub2;
            RegTensor<float> square1;
            RegTensor<float> square2;
            RegTensor<float> varSum1;
            RegTensor<float> varSum2;
            RegTensor<float> varSum;
            RegTensor<float> var;

            MaskReg pregTail = UpdateMask<float>(aTail);
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t a = 0; a < currentANum; a++) {
                LoadRegForDtype(xInUb, x1, pregFull, (a * aStride));
                LoadRegForDtype(xInUb + VL_B32, x2, pregTail, (a * aStride));
                Muls(meanSum1, x1, n, pregFull);
                Muls(meanSum2, x2, n, pregTail);
                Add(meanSum, meanSum1, meanSum2, pregFull);
                Reduce<ReduceType::SUM>(mean, meanSum, pregFull);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

                Duplicate(meanDup, mean, pregFull);
                Sub(xMeanSub1, x1, meanDup, pregFull);
                Sub(xMeanSub2, x2, meanDup, pregTail);
                StoreRegForDtype(xSubMeanUb, xMeanSub1, pregFull, (a * aStride));
                StoreRegForDtype(xSubMeanUb, xMeanSub2, pregTail, (a * aStride + VL_B32));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregTail);
                Muls(varSum1, square1, n, pregFull);
                Muls(varSum2, square2, n, pregTail);
                Add(varSum, varSum1, varSum2, pregFull);
                Reduce<ReduceType::SUM>(var, varSum, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateMeanVarRCommon(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                   __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                   __ubuf__ float* tmpUb, uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = 1.0f / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;
        uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
        uint16_t fullLoopCount = reduceNum / VL_B32;
        uint32_t tailCount = reduceNum - static_cast<uint32_t>(fullLoopCount) * VL_B32;
        
        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> meanAccum;
            RegTensor<float> meanSum;
            RegTensor<float> meanDup;
            RegTensor<float> xMeanSub;
            RegTensor<float> square;
            RegTensor<float> varAccum;
            RegTensor<float> varSum;
            
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;
            
            for (uint16_t a = 0; a < currentANum; a++) {
                // 第一遍：计算 mean
                Duplicate(meanAccum, 0.0f, pregFull);
                
                for (uint16_t r = 0; r < fullLoopCount; r++) {
                    LoadRegForDtype(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                    Muls(x1, x1, n, pregFull);
                    Add(meanAccum, meanAccum, x1, pregFull);
                }
                
                if (tailCount > 0) {
                    uint32_t sregTail = tailCount;
                    pregLoop = UpdateMask<float>(sregTail);
                    LoadRegForDtype(xInUb, x1, pregLoop, (fullLoopCount * VL_B32 + a * aStride));
                    Muls(x1, x1, n, pregLoop);
                    Add(meanAccum, meanAccum, x1, pregLoop);
                }
                
                Reduce<ReduceType::SUM>(meanSum, meanAccum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, meanSum, pregOne);
                Duplicate(meanDup, meanSum, pregFull);
                
                // 第二遍：计算 variance
                Duplicate(varAccum, 0.0f, pregFull);
                
                for (uint16_t r = 0; r < fullLoopCount; r++) {
                    LoadRegForDtype(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                    Sub(xMeanSub, x1, meanDup, pregFull);
                    StoreRegForDtype(xSubMeanUb, xMeanSub, pregFull, (r * VL_B32 + a * aStride));
                    Mul(square, xMeanSub, xMeanSub, pregFull);
                    Muls(square, square, n, pregFull);
                    Add(varAccum, varAccum, square, pregFull);
                }
                
                if (tailCount > 0) {
                    uint32_t sregTail = tailCount;
                    pregLoop = UpdateMask<float>(sregTail);
                    LoadRegForDtype(xInUb, x1, pregLoop, (fullLoopCount * VL_B32 + a * aStride));
                    Sub(xMeanSub, x1, meanDup, pregLoop);
                    StoreRegForDtype(xSubMeanUb, xMeanSub, pregLoop, (fullLoopCount * VL_B32 + a * aStride));
                    Mul(square, xMeanSub, xMeanSub, pregLoop);
                    Muls(square, square, n, pregLoop);
                    Add(varAccum, varAccum, square, pregLoop);
                }
                
                Reduce<ReduceType::SUM>(varSum, varAccum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, varSum, pregOne);
            }
        }
    }

    // 原始 F32 权重版本
    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb, __ubuf__ U* gammaInUb,
                                                __ubuf__ T* yOutUb, __ubuf__ float* rstdOutUb, uint16_t currentANum)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
        uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
        uint16_t remainderLoop = currentANum - remainderA;
        __ubuf__ float* rstdOutUbPair = rstdOutUb + 1;
        __ubuf__ float* rstdOutUbRemainder = rstdOutUb + remainderA;

        __VEC_SCOPE__
        {
            RegTensor<float> beta;
            RegTensor<float> gamma;
            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> rsqrtRemainder;
            MaskReg pregLoop;

            for (uint16_t a = 0; a < static_cast<uint16_t>(currentANum / static_cast<uint16_t>(NUM_TWO)); a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gamma, pregLoop, (r * VL_B32));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, beta, pregLoop, (r * VL_B32));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        MulDstAdd(y1, gamma, beta, pregLoop);
                        MulDstAdd(y2, gamma, beta, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(y1, y1, gamma, pregLoop);
                            Mul(y2, y2, gamma, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(y1, y1, beta, pregLoop);
                            Add(y2, y2, beta, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                }
            }
            for (uint16_t a = 0; a < remainderLoop; a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
                uint32_t sreg1 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg1);
                    LoadRegForDtype(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop, (r * VL_B32));
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gamma, pregLoop, (r * VL_B32));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, beta, pregLoop, (r * VL_B32));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        MulDstAdd(yRemainder, gamma, beta, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(yRemainder, yRemainder, gamma, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(yRemainder, yRemainder, beta, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb + aStride * remainderA, yRemainder, pregLoop, (r * VL_B32));
                }
            }
        }
    }

    // 新增：使用预转换 F32 权重的版本
    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVFF32(__ubuf__ float* xSubMeanUb, __ubuf__ float* betaInUb, 
                                                    __ubuf__ float* gammaInUb, __ubuf__ T* yOutUb, 
                                                    __ubuf__ float* rstdOutUb, uint16_t currentANum)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
        uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
        uint16_t remainderLoop = currentANum - remainderA;
        __ubuf__ float* rstdOutUbPair = rstdOutUb + 1;
        __ubuf__ float* rstdOutUbRemainder = rstdOutUb + remainderA;

        __VEC_SCOPE__
        {
            RegTensor<float> beta;
            RegTensor<float> gamma;
            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> rsqrtRemainder;
            MaskReg pregLoop;

            for (uint16_t a = 0; a < static_cast<uint16_t>(currentANum / static_cast<uint16_t>(NUM_TWO)); a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (hasGammaFlag) {
                        DataCopy(gamma, gammaInUb + r * VL_B32);  // 直接加载 F32
                    }
                    if constexpr (hasBetaFlag) {
                        DataCopy(beta, betaInUb + r * VL_B32);  // 直接加载 F32
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        MulDstAdd(y1, gamma, beta, pregLoop);
                        MulDstAdd(y2, gamma, beta, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(y1, y1, gamma, pregLoop);
                            Mul(y2, y2, gamma, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(y1, y1, beta, pregLoop);
                            Add(y2, y2, beta, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                }
            }
            for (uint16_t a = 0; a < remainderLoop; a++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
                uint32_t sreg1 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg1);
                    LoadRegForDtype(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop, (r * VL_B32));
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (hasGammaFlag) {
                        DataCopy(gamma, gammaInUb + r * VL_B32);
                    }
                    if constexpr (hasBetaFlag) {
                        DataCopy(beta, betaInUb + r * VL_B32);
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        MulDstAdd(yRemainder, gamma, beta, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(yRemainder, yRemainder, gamma, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(yRemainder, yRemainder, beta, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb + aStride * remainderA, yRemainder, pregLoop, (r * VL_B32));
                }
            }
        }
    }

    __aicore__ inline void CopyOutMean(int64_t offset, int64_t currentANum)
    {
        LocalTensor<float> meanOutUb = meanQueue_.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm_[offset], meanOutUb, copyInParams);
    }

    __aicore__ inline void CopyOutRstd(int64_t offset, int64_t currentANum)
    {
        LocalTensor<float> rstdOutUb = rstdQueue_.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(rstdGm_[offset], rstdOutUb, copyInParams);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> yOutUb = yQueue_.template DeQue<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentANum;
        copyInParams.blockLen = tl_->r * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(yGm_[offset], yOutUb, copyInParams);
        yQueue_.FreeTensor(yOutUb);
    }

    /* global memory address */
    GlobalTensor<T> xGm_;
    GlobalTensor<U> betaGm_;
    GlobalTensor<U> gammaGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<M> meanGm_;
    GlobalTensor<M> rstdGm_;

    /* variable */
    bool hasGamma_ = true;
    bool hasBeta_ = true;
    bool hasBf16Weights_ = false;
    int64_t elemNum_ = -1;
    uint16_t blockIdx_ = 0;
    uint16_t blockNum_ = 1;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    const LayerNormV4TilingDataRegBaseTwoPassPerf* tl_ = nullptr;

    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> gammaBetaQueue_;
    TQue<QuePosition::VECIN, 1> weightF32Queue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> meanQueue_;
    TQue<QuePosition::VECOUT, 1> rstdQueue_;
    TBuf<TPosition::VECCALC> tmpBuf;

    LocalTensor<U> gammaBetaInUb_;
    LocalTensor<float> weightF32InUb_;
};
} // namespace LayerNormV4

#endif // LAYER_NORM_V4_TWO_PASS_PERF_H