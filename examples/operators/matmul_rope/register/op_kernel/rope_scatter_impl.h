#ifndef MEGAKERNEL_ROPE_SCATTER_IMPL_H
#define MEGAKERNEL_ROPE_SCATTER_IMPL_H

namespace matmulRope {

constexpr Reg::CastTrait kRopeCastBf16ToFp32 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr Reg::CastTrait kRopeCastFp32ToBf16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// Convert one or more 64-element RoPE rows from the split-half layout
// [even(32), odd(32)] produced by RotaryPosEmb to the native GLM-5.2 ABI
// [even0, odd0, even1, odd1, ...].  This follows the A5 register sequence
// used by the validated indexer_rope arch35 kernel.  In particular, only
// 32 FP32 lanes are valid in each half before Interleave; treating all 64
// lanes as valid reads past the second half and corrupts the output.
__simd_vf__ inline void SplitHalfToInterleavedBf16(
    __ubuf__ bfloat16_t *data, uint32_t row, uint32_t col)
{
    for (uint32_t r = 0; r < row; ++r) {
        MicroAPI::RegTensor<bfloat16_t> evenBf16;
        MicroAPI::RegTensor<bfloat16_t> oddBf16;
        MicroAPI::RegTensor<bfloat16_t> outputBf16;
        MicroAPI::RegTensor<float> even;
        MicroAPI::RegTensor<float> odd;
        MicroAPI::RegTensor<float> interleaved;
        MicroAPI::RegTensor<float> unused;

        uint32_t pairCount = col >> 1;
        uint32_t fullCount = col;
        MicroAPI::MaskReg pairMask = MicroAPI::UpdateMask<float>(pairCount);
        MicroAPI::MaskReg fullMask = MicroAPI::UpdateMask<float>(fullCount);
        __ubuf__ bfloat16_t *rowData = data + r * col;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            evenBf16, rowData);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            oddBf16, rowData + (col >> 1));
        MicroAPI::Cast<float, bfloat16_t, kRopeCastBf16ToFp32>(
            even, evenBf16, pairMask);
        MicroAPI::Cast<float, bfloat16_t, kRopeCastBf16ToFp32>(
            odd, oddBf16, pairMask);
        MicroAPI::Interleave<float>(interleaved, unused, even, odd);
        MicroAPI::Cast<bfloat16_t, float, kRopeCastFp32ToBf16>(
            outputBf16, interleaved, fullMask);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(
            rowData, outputBf16, fullMask);
    }
}
/**
 * @brief GatherSinCos 读取rope所需的sin和cos系数，并进行预处理，rope中sin的-1系数会在此处融合进sin中；
 * @param cosLocal cos搬运的位置;
 * @param sinLocal sin搬运的位置;rope中sin的-1系数会在此处融合进sin中；
 * @param cosGm cos在GM的位置，可以认为一个token有col个系数；整体连续排布
 * @param sinGm sin在GM的位置，同上
 * @param tokenIndex 从哪个token开始读取
 * @param curVecToken 读取多少个token的系数
 * @param shareTmpUb 临时buffer 内部需要的空间为 [2 * curVecToken * col * sizeof(bfloat16_t)]
 * @param row 行数；预留参数
 * @param col 列数
 */
template <typename T, typename O>
__aicore__ inline void GatherSinCos(LocalTensor<O> &cosLocal, LocalTensor<O> &sinLocal, const GlobalTensor<T> &cosGm,
    const GlobalTensor<T> &sinGm, int64_t tokenIndex, int64_t curVecToken,
    LocalTensor<uint8_t> &shareTmpUb, int64_t row, int64_t col) {
    int64_t offset = col * tokenIndex;
    int64_t curDataSize = col * curVecToken;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if constexpr (IsSameType<O, float>::value) {
        auto tmpUbBf16 = shareTmpUb.ReinterpretCast<bfloat16_t>();
        DataCopy(tmpUbBf16, cosGm[offset], curDataSize);
        DataCopy(tmpUbBf16[curDataSize], sinGm[offset], curDataSize);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(cosLocal, tmpUbBf16, RoundMode::CAST_NONE, curDataSize);
        Cast(sinLocal, tmpUbBf16[curDataSize], RoundMode::CAST_NONE, curDataSize);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        DataCopy(cosLocal, cosGm[offset], curDataSize);
        DataCopy(sinLocal, sinGm[offset], curDataSize);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(O));
    Muls<O>(sinLocal, sinLocal, -1.0f, col >> 1, curVecToken, {1, 1, blockNumPerRow, blockNumPerRow});
    AscendC::PipeBarrier<PIPE_V>();
}

/**
 * @brief RotaryPosEmb, 同时做row行的RotaryPosEmb，每一行的元素为col
 * @param outputLocal 输出tensor [row * col]，支持和inputLocal是同一块空间
 * @param inputLocal 输入tensor [row * col]
 * @param cosLocal cos系数tensor [(row - 1) * sinCosRepStride + col]
 * @param sinLocal sin系数tensor [(row - 1) * sinCosRepStride + col] - 1 应已在sin中
 * @param shareTmpUb 临时buffer 内部需要的空间为 [2 * row * col * sizeof(C)]
 * @param row 待处理的行数
 * @param col 待处理的列数  col <= 512 / sizeof(C)
 * @param sinCosRepStride 行与行之间sin/cos系数的偏移，单位为元素个数。
 */
template <typename C>
__aicore__ inline void RotaryPosEmb(const LocalTensor<C> &outputLocal, const LocalTensor<C> &inputLocal,
    const LocalTensor<C> &cosLocal, const LocalTensor<C> &sinLocal,
    const LocalTensor<uint8_t> &shareTmpUb, uint64_t row, uint64_t col,
    uint8_t sinCosRepStride)
{
    uint64_t cnt = row * col;
    uint64_t rsvdCnt = 0;
    LocalTensor<C> reArrLocal = shareTmpUb.ReinterpretCast<C>();
    LocalTensor<C> outputLocalSinTmp = shareTmpUb.ReinterpretCast<C>()[cnt];
    GatherMaskParams gatherMaskParams = {
        1, // repeatTimes
        1, // src0BlockStride
        0, // src0RepeatStride
        0  // src1RepeatStride
    };
    // GatherMask built-in pattern 1 selects even indices (0, 2, ...).
    GatherMask(reArrLocal, inputLocal, 1, true, col * row, gatherMaskParams, rsvdCnt);
    // Built-in pattern 2 selects odd indices (1, 3, ...).
    GatherMask(reArrLocal[cnt >> 1], inputLocal, 2, true, col * row, gatherMaskParams, rsvdCnt);
    AscendC::PipeBarrier<PIPE_V>();
    uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(C));
    uint8_t blockNumPerRowHalf = blockNumPerRow >> 1;
    uint8_t blockNumSinCosRepStride = sinCosRepStride / (ALIGN_BLOCK_SIZE / sizeof(C));
    BinaryRepeatParams mulParams = {
        1,                      // dstBlkStrideIn
        1,                      // src0BlkStrideIn
        1,                      // src1BlkStrideIn
        blockNumPerRow,         // dstRepStrideIn
        blockNumPerRowHalf,     // src0RepStrideIn
        blockNumSinCosRepStride // src1RepStrideIn
    };
    Mul(outputLocal, reArrLocal, cosLocal, col >> 1, row, mulParams);
    Mul(outputLocal[col >> 1], reArrLocal[cnt >> 1], cosLocal[col >> 1], col >> 1, row, mulParams);
    Mul(outputLocalSinTmp, reArrLocal[cnt >> 1], sinLocal, col >> 1, row, mulParams);
    Mul(outputLocalSinTmp[col >> 1], reArrLocal, sinLocal[col >> 1], col >> 1, row, mulParams);
    AscendC::PipeBarrier<PIPE_V>();
    Add(outputLocal, outputLocal, outputLocalSinTmp, cnt);
}

/**
 * @brief RotaryPosEmbPerTensor 对一个tensor进行RotartPosEmb，tensor的维度为[row * col]
          行与行之间sin/cos公用；
          C：ropeComputType, float
 * @param outputLocal 输出tensor
 * @param inputGm 输入tensor
 * @param cosLocal cos系数
 * @param sinLocal sin系数
 * @param shareTmpUb 临时buffer，需要大小为 cnt * 5 * sizeof(float)
 * @param ropeParams 描述待处理数据的排布，包括
          row 行数
          col 列数
          stride 一行的真实长度
 * @param channelDeqScaleGm 量化参数；该tensor的每个元素不同
 * @param scale 量化参数；该tensor共用
 */
template <typename T, typename C, typename O, bool enableDequant = false>
__aicore__ inline void RotaryPosEmbPerTensor(LocalTensor<O> &outputLocal, const GlobalTensor<T> &inputGm,
    const LocalTensor<C> &cosLocal, const LocalTensor<C> &sinLocal,
    LocalTensor<uint8_t> &shareTmpUb, Rectangle &rectangle)
{
    int64_t cnt = rectangle.row * rectangle.col;
    int64_t baseOffset = 0;
    LocalTensor<C> kFp32Local = shareTmpUb.ReinterpretCast<C>()[baseOffset];

    DataCopyExtParams copyParams{static_cast<uint16_t>(rectangle.row),
        static_cast<uint32_t>(rectangle.col * sizeof(T)),
        static_cast<uint32_t>((rectangle.stride - rectangle.col) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<C, float>::value) {
        // Fine path: X is already BF16 (q_b out_dtype=1). Copy into a BF16
        // scratch then upcast — the FP32→BF16 boundary below is then a no-op.
        LocalTensor<bfloat16_t> tmpBf16 =
            shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 4]
                .template ReinterpretCast<bfloat16_t>();
        DataCopyPad(tmpBf16, inputGm, copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(kFp32Local, tmpBf16, RoundMode::CAST_NONE, cnt);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        DataCopyPad(kFp32Local, inputGm, copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Native q_b npu_quant_matmul materializes BF16 before RoPE.  Preserve
        // Mega's FP32 graph ABI while matching that boundary in the fused
        // consumer.  Scratch region 4 is unused by the rotary implementation.
        LocalTensor<bfloat16_t> kBf16Boundary =
            shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 4]
                .template ReinterpretCast<bfloat16_t>();
        Cast(kBf16Boundary, kFp32Local, RoundMode::CAST_RINT, cnt);
        AscendC::PipeBarrier<PIPE_V>();
        Cast(kFp32Local, kBf16Boundary, RoundMode::CAST_NONE, cnt);
        AscendC::PipeBarrier<PIPE_V>();
    }

    LocalTensor<C> ropeShareUB = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt];
    // RotaryPosEmb内部需要 2*cnt
    LocalTensor<C> kFp32OutputLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 3];
    uint64_t rsvdCnt = 0;

    RotaryPosEmb(kFp32OutputLocal, kFp32Local, cosLocal, sinLocal, ropeShareUB.template ReinterpretCast<uint8_t>(),
        rectangle.row, rectangle.col, 0);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(outputLocal, kFp32OutputLocal, RoundMode::CAST_RINT, cnt);
    AscendC::PipeBarrier<PIPE_V>();
    static_assert(IsSameType<O, bfloat16_t>::value,
        "GLM-5.2 RoPE layout conversion expects BF16 output");
    SplitHalfToInterleavedBf16(
        (__ubuf__ bfloat16_t *)outputLocal.GetPhyAddr(),
        rectangle.row, rectangle.col);
}
}  // matmulRope

#endif // MEGAKERNEL_ROPE_SCATTER_IMPL_H
