#ifndef MEGAKERNEL_VF_RMS_NORM_H
#define MEGAKERNEL_VF_RMS_NORM_H

#include "kernel_tensor.h"

namespace rmsNormRope {
constexpr uint64_t FLOAT_REP_SIZE = 64;

template <typename InType, typename GammaType, typename C, typename OutType>
__simd_vf__ void RmsNormVFImpl(__ubuf__ InType *inputBuf, __ubuf__ GammaType *gammaBuf, __ubuf__ OutType *outputBuf,
    uint32_t cnt, uint32_t repeatTimes, const RmsNormScatterParam rmsNormScatterParams) {
    MicroAPI::RegTensor<C> vregSum;
    MicroAPI::RegTensor<C> vregSumReduce;
    MicroAPI::RegTensor<C> vregDiv;
    MicroAPI::RegTensor<C> vregSquareRoot;

    MicroAPI::MaskReg pregAll = MicroAPI::CreateMask<C, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg pregFirst = MicroAPI::CreateMask<C, MicroAPI::MaskPattern::VL1>();

    static constexpr MicroAPI::CastTrait castTraitB162B32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    MicroAPI::Duplicate<C, C>(vregSum, 0.0);

    for (uint16_t i = 0; i < uint16_t(repeatTimes); ++i) {
        MicroAPI::RegTensor<C> vregXCast;
        MicroAPI::RegTensor<C> vregXSquare;
        uint64_t loopOffset = i * FLOAT_REP_SIZE;

        MicroAPI::LoadAlign<C, MicroAPI::LoadDist::DIST_NORM>(vregXCast, inputBuf + loopOffset);
        MicroAPI::Mul<C, MicroAPI::MaskMergeMode::ZEROING>(vregXSquare, vregXCast, vregXCast, pregAll);
        MicroAPI::Add<C, MicroAPI::MaskMergeMode::ZEROING>(vregSum, vregXSquare, vregSum, pregAll);
    }

    MicroAPI::Reduce<MicroAPI::ReduceType::SUM, C, C, MicroAPI::MaskMergeMode::ZEROING>(vregSumReduce, vregSum,
        pregAll);
    MicroAPI::Muls<C, C, MicroAPI::MaskMergeMode::ZEROING>(vregSumReduce, vregSumReduce, rmsNormScatterParams.reciprocal,
        pregFirst);
    MicroAPI::Adds<C, C, MicroAPI::MaskMergeMode::ZEROING>(vregSumReduce, vregSumReduce, rmsNormScatterParams.epsilon,
        pregFirst);
    MicroAPI::Sqrt<C, MicroAPI::MaskMergeMode::ZEROING>(vregSquareRoot, vregSumReduce, pregFirst);
    MicroAPI::Duplicate<C, MicroAPI::HighLowPart::LOWEST, MicroAPI::MaskMergeMode::ZEROING>(vregDiv, vregSquareRoot,
        pregAll);

    for (uint16_t i = 0; i < uint16_t(repeatTimes); ++i) {
        MicroAPI::RegTensor<C> vregXCast;
        MicroAPI::RegTensor<GammaType> vregGamma;
        MicroAPI::RegTensor<C> vregGammaCast;
        uint16_t loopOffset = i * FLOAT_REP_SIZE;

        MicroAPI::LoadAlign<C, MicroAPI::LoadDist::DIST_NORM>(vregXCast, inputBuf + loopOffset);
        MicroAPI::LoadAlign<GammaType, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregGamma, gammaBuf + loopOffset);
        MicroAPI::Cast<C, GammaType, castTraitB162B32>(vregGammaCast, vregGamma, pregAll);

        MicroAPI::Div<C, MicroAPI::MaskMergeMode::ZEROING>(vregXCast, vregXCast, vregDiv, pregAll);
        MicroAPI::Mul<C, MicroAPI::MaskMergeMode::ZEROING>(vregXCast, vregXCast, vregGammaCast, pregAll);

        MicroAPI::StoreAlign<OutType, MicroAPI::StoreDist::DIST_NORM>(outputBuf + loopOffset, vregXCast, pregAll);
    }
}

/**
 * @brief RmsNormVF 对一行进行rmsnorm
 * @param outputLocal 输出tensor [1, col]
 * @param inputLocal 输入tensor [1, col]
 * @param gammaLocal gamma参数tensor [1, col]
 * @param rmsNormScatterParams rmsNrom计算所需系数，包括
          col 列数，对应headSizeCq或headSizeCkv
          reciprocal ，1/N
          epsilon，防止除零极小数
 */
template <typename InType, typename GammaType, typename C, typename OutType>
__aicore__ inline void RmsNormVF(const LocalTensor<OutType> &outputLocal, const LocalTensor<InType> &inputLocal,
    const LocalTensor<GammaType> &gammaLocal, const RmsNormScatterParam rmsNormScatterParams) {
    uint32_t cnt = rmsNormScatterParams.col;
    uint32_t repeatTimes = (cnt + FLOAT_REP_SIZE - 1) / FLOAT_REP_SIZE;

    __ubuf__ InType *inputBuf = (__ubuf__ InType *)inputLocal.GetPhyAddr();
    __ubuf__ GammaType *gammaBuf = (__ubuf__ GammaType *)gammaLocal.GetPhyAddr();
    __ubuf__ OutType *outputBuf = (__ubuf__ OutType *)outputLocal.GetPhyAddr();

    RmsNormVFImpl<InType, GammaType, C, OutType>(inputBuf, gammaBuf, outputBuf, cnt, repeatTimes, rmsNormScatterParams);

    if (unlikely(rmsNormScatterParams.isScaleEnable)) {
        AscendC::PipeBarrier<PIPE_V>();
        Muls(outputLocal, outputLocal, rmsNormScatterParams.scale, cnt);
    }
}
}  // namespace rmsNormRope

#endif // MEGAKERNEL_VF_RMS_NORM_H
