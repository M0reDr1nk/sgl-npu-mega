#ifndef MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_IMPL_H
#define MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_IMPL_H

#include "rms_norm_dynamic_mxfp8_common.h"
#include "vf/vf_rms_norm.h"
#include "vf/vf_dynamic_quant.h"

namespace rmsNormDynamicMxQuant {
/**
 * @brief RmsNormNormal rmsNorm流程
 * @param outputLocal 输出tensor，[B * S1, H]
 * @param inputGm 输入tensor，[B * S1, H]，dtype支持fp32
 * @param gammaLocal 系数gamma [H]，dtype只支持bf16
 * @param shareTmpUb 临时buffer 所需空间[2 * cnt * sizeof(float) + ALIGN_BLOCK_SIZE]
          ALIGN_BLOCK_SIZE = 32Bytes, cnt = row * col
 * @param rmsNormParams rms所需系数，包括
          reciprocal rmsnorm系数reciprocal
          epsilon rmsnorm系数epsilon
          row 处理的行数；预留参数，当前仅支持单个batch的处理，row为1，对应S1
          col 列数，对应H
 */
__aicore__ inline void RmsNormNormal(const LocalTensor<float> &outputLocal, const GlobalTensor<float> &inputGm,
    const LocalTensor<bfloat16_t> &gammaLocal, const LocalTensor<uint8_t> &shareTmpUb, RmsNormParam &rmsNormParams) {
    int64_t cnt = rmsNormParams.col;
    LocalTensor<float> xFp32Local = shareTmpUb.ReinterpretCast<float>();

    // load input [1, col]
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(rmsNormParams.col * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    DataCopyPad(xFp32Local, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Native npu_quant_matmul materializes BF16 at the q_a projection
    // boundary.  Mega keeps the graph tensor as FP32, so reproduce Native's
    // boundary rounding inside the fused RMSNorm consumer without adding an
    // unsupported graph-level cast node.
    LocalTensor<bfloat16_t> xBf16Boundary =
        shareTmpUb[rmsNormParams.col * sizeof(float)]
            .ReinterpretCast<bfloat16_t>();
    Cast(xBf16Boundary, xFp32Local, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    Cast(xFp32Local, xBf16Boundary, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

    RmsNormVF<float, bfloat16_t, float, float>(outputLocal, xFp32Local, gammaLocal, rmsNormParams);
    AscendC::PipeBarrier<PIPE_V>();
}

/**
 * @brief RmsNormDynamicMxfp8 rmsNorm + dynamicMxfp8Quant融合流程
 * @param outputLocal 输出tensor，[B * S1, H], 量化完后为int8
 * @param outputScales dynamicQuant计算系数输出
 * @param inputGm 输入tensor，[B * S1, H]，dtype支持fp32
 * @param gammaLocal 输入tensor，[H, ], dtype只支持bf16
 * @param smoothLocal dynamicQuant平滑参数
 * @param shareTmpUb 临时buffer 所需空间[(4 * cnt + 8) * sizeof(float)] cnt = row * col
 * @param rmsNormParams rms所需系数，包括
          reciprocal rmsnorm系数reciprocal
          epsilon rmsnorm系数epsilon
          row 处理的行数；预留参数，当前仅支持单个batch的处理，row为1，对应S1
          col 列数，对应H
 * @param enableSmoothScalesCq 表示是否有smoothGm的需求
 */
__aicore__ inline void
RmsNormDynamicMxfp8Quant(const LocalTensor<FP8E4M3> &outputLocal, const LocalTensor<FP8E8M0> &outputScales,
    const GlobalTensor<float> &inputGm, const LocalTensor<bfloat16_t> &gammaLocal,
    const LocalTensor<uint8_t> &shareTmpUb, RmsNormParam &rmsNormParams) {
    int64_t cnt = rmsNormParams.col;
    LocalTensor<float> xFp32Local = shareTmpUb.ReinterpretCast<float>();
    RmsNormNormal(xFp32Local, inputGm, gammaLocal, shareTmpUb[rmsNormParams.col * sizeof(float)], rmsNormParams);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<bfloat16_t> xBf16Local = xFp32Local[cnt].template ReinterpretCast<bfloat16_t>();
    Cast(xBf16Local, xFp32Local, RoundMode::CAST_ROUND, cnt);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> outputScalesLocal = outputScales.template ReinterpretCast<uint16_t>();
    LocalTensor<int8_t> outLocal = outputLocal.template ReinterpretCast<int8_t>();
    LocalTensor<uint8_t> tmpLocal = xBf16Local[cnt].template ReinterpretCast<uint8_t>();
    DynamicQuantPerBlockMxfp8Vf<bfloat16_t, FP8E4M3>(outLocal, outputScalesLocal, xBf16Local, tmpLocal,
        1, rmsNormParams.col);
    LocalTensor<uint8_t> scale = outputScalesLocal.template ReinterpretCast<uint8_t>();
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace rmsNormDynamicMxQuant

#endif // MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_IMPL_H
