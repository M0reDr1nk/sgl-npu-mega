#ifndef MEGAKERNEL_VF_PER_TILE_QUANT_H
#define MEGAKERNEL_VF_PER_TILE_QUANT_H

namespace rmsNormRope {
constexpr float INT8_MAX_VALUE = 127.0f;
constexpr float FP8_E4M3FN_MAX_VALUE = 448.0f;
constexpr float HIFLOAT8_MAX_VALUE = 32768.0f;
constexpr uint8_t PER_TILE_QUANT_MODE = 1;
#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
constexpr float NEG_INFINITY = -INFINITY;

template <typename T, typename C, typename O, uint8_t M = 0> // M=0为fp8全量化pertoken量化；M=1为fp8全量化pertile量化
__simd_vf__ void ComputeVFImpl(__ubuf__ T *xAddr, __ubuf__ O *yAddr, __ubuf__ float *scaleAddr, uint32_t rowIndex,
    uint32_t rowCount, uint32_t dtypeSize, uint16_t VL, uint16_t vfLoop,
    const float alphaValue) {
    constexpr static AscendC::MicroAPI::CastTrait castTraitB16ToF32 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    constexpr static AscendC::MicroAPI::CastTrait castTraitPack2 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF32ToHalf = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ODD};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF32ToHif8 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_ROUND};
    static constexpr AscendC::MicroAPI::DivSpecificMode mode = {AscendC::MicroAPI::MaskMergeMode::ZEROING, true};
    AscendC::MicroAPI::RegTensor<T> xInput;         // 搬入的x
    AscendC::MicroAPI::RegTensor<float> xFp32;      // cast成float之后的x
    AscendC::MicroAPI::RegTensor<float> xFp32Abs;   // x的绝对值absvalue
    AscendC::MicroAPI::RegTensor<float> xMaxAbs;    // x的abs与-inf比较的结果，可以认为是x的absvalue的一些最大值
    AscendC::MicroAPI::RegTensor<float> xReduceMax; // reduceMax
    AscendC::MicroAPI::RegTensor<float> xScale;     // scale
    AscendC::MicroAPI::RegTensor<float> xScaleDup;  // Duplicate之后的scale，为了和input一起得到y
    AscendC::MicroAPI::RegTensor<float> xNorm;      // input/scale
    AscendC::MicroAPI::RegTensor<half> yHalf;       // float-->half-->int8
    AscendC::MicroAPI::RegTensor<O> yOutput;        // 最终y

    AscendC::MicroAPI::MaskReg validMask0; // 有效掩码
    AscendC::MicroAPI::MaskReg fullMask1 =
        AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>(); // 启用所有通道，全掩码
    AscendC::MicroAPI::MaskReg validMask2;

    AscendC::MicroAPI::UnalignRegForStore ureg0;
    AscendC::MicroAPI::Duplicate(xMaxAbs, NEG_INFINITY, fullMask1);
    uint32_t sreg0 = rowCount;

    // 计算量化参数
    for (uint16_t j = 0; j < vfLoop; j++) {
        validMask0 = AscendC::MicroAPI::UpdateMask<float>(sreg0); // 有效元素
        if constexpr (!std::is_same<T, float>::value) {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                xInput, xAddr + rowIndex * rowCount + j * VL);
            AscendC::MicroAPI::Cast<float, T, castTraitB16ToF32>(xFp32, xInput, validMask0);
        } else {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_NORM>(xFp32, xAddr + rowIndex * rowCount +
                                                                                               j * VL);
        }
        AscendC::MicroAPI::Abs(xFp32Abs, xFp32, validMask0);
        AscendC::MicroAPI::Max(xMaxAbs, xFp32Abs, xMaxAbs, fullMask1);
    }
    AscendC::MicroAPI::Reduce<MicroAPI::ReduceType::MAX, float, float, MicroAPI::MaskMergeMode::ZEROING>(
        xReduceMax, xMaxAbs, fullMask1);
    if constexpr (M == PER_TILE_QUANT_MODE) {
        constexpr float epsilonValue = 1e-4f;
        AscendC::MicroAPI::RegTensor<float> epsilonReg;
        AscendC::MicroAPI::Duplicate(epsilonReg, epsilonValue, fullMask1);
        AscendC::MicroAPI::Max(xReduceMax, xReduceMax, epsilonReg, fullMask1); // regtensor类型
    }
    AscendC::MicroAPI::Muls(xScale, xReduceMax, alphaValue, fullMask1);
    AscendC::MicroAPI::Duplicate(xScaleDup, xScale, fullMask1);
    AscendC::MicroAPI::StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(scaleAddr, xScale, ureg0,
        1);

    uint32_t sreg1 = rowCount;
    for (uint16_t j = 0; j < vfLoop; j++) {
        auto addr = yAddr + rowIndex * rowCount + j * VL;
        validMask2 = AscendC::MicroAPI::UpdateMask<float>(sreg1);
        if constexpr (!std::is_same<T, float>::value) {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                xInput, xAddr + rowIndex * rowCount + j * VL);
            AscendC::MicroAPI::Cast<float, T, castTraitB16ToF32>(xFp32, xInput, validMask2);
        } else {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_NORM>(xFp32, xAddr + rowIndex * rowCount +
                                                                                               j * VL);
        }
        AscendC::MicroAPI::Div(xNorm, xFp32, xScaleDup, validMask2);
        if constexpr (std::is_same<O, fp8_e4m3fn_t>::value) {
            AscendC::MicroAPI::Cast<O, float, castTraitPack2>(yOutput, xNorm, validMask2);
        } else if constexpr (std::is_same<O, hifloat8_t>::value) {
            AscendC::MicroAPI::Cast<O, float, castTraitF32ToHif8>(yOutput, xNorm, validMask2);
        } else {
            AscendC::MicroAPI::Cast<half, float, castTraitF32ToHalf>(yHalf, xNorm, validMask2);
            AscendC::MicroAPI::Cast<O, half, castTraitPack2>(yOutput, yHalf, validMask2);
        }
        AscendC::MicroAPI::StoreAlign<O, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(addr, yOutput, validMask2);
    }
    AscendC::MicroAPI::StoreUnAlignPost(scaleAddr, ureg0, 0);
}

/**
 * @brief QuantPerTileVF 计算一行中每个tile的最大值，并计算量化参数和量化后的激活
 * @param outputLocal 输出tensor [row * col]，row为rmsnorm输出的结果，均为1
 * @param inputLocal 输入tensor [row * col]
 * @param quantScaleLocal 量化参数tensor [row, col / tileSize]
 * @param row 处理数据的行数，默认为1 后续可拓展
 * @param col 处理数据的列数
 * @param tileSize tile的大小 当前只支持128，且col可被tileSize整除
 */
template <typename T, typename C, typename O>
__aicore__ inline void QuantPerTileVF(const LocalTensor<O> &outputLocal, const LocalTensor<T> &inputLocal,
    const LocalTensor<C> &quantScaleLocal, const uint32_t row, const uint32_t col,
    const uint32_t tileSize) {
    static_assert(std::is_same<C, float>::value,
        "QuantPerTileVF scale output must be FP32");
    uint32_t cnt = row * col;
    __ubuf__ T *inputBuf = (__ubuf__ T *)inputLocal.GetPhyAddr();
    __ubuf__ float *quantScaleBuf = (__ubuf__ float *)quantScaleLocal.GetPhyAddr();
    __ubuf__ O *outputBuf = (__ubuf__ O *)outputLocal.GetPhyAddr();
    uint32_t dtypeSize = sizeof(float);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (tileSize + VL - 1) / VL;
    constexpr float maxValue = std::is_same<O, fp8_e4m3fn_t>::value ? FP8_E4M3FN_MAX_VALUE : std::is_same<O, hifloat8_t>::value ? HIFLOAT8_MAX_VALUE
                                                                                                                                : INT8_MAX_VALUE;
    const float alphaValue = static_cast<float>(1.0) / maxValue;
    uint32_t loopCount = cnt / tileSize;
    for (uint32_t rowIndex = 0; rowIndex < loopCount; rowIndex++) {
        ComputeVFImpl<T, C, O, PER_TILE_QUANT_MODE>(inputBuf, outputBuf, quantScaleBuf + rowIndex, rowIndex, tileSize,
            dtypeSize, VL, vfLoop, alphaValue);
    }
}
} // namespace rmsNormRope
#endif // MEGAKERNEL_VF_PER_TILE_QUANT_H
