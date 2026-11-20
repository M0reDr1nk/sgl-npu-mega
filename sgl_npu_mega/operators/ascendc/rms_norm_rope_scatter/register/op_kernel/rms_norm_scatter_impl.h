#ifndef MEGAKERNEL_RMS_NORM_SCATTER_IMPL_H
#define MEGAKERNEL_RMS_NORM_SCATTER_IMPL_H

#include "rms_norm_rope_scatter_common.h"
#include "vf/vf_rms_norm.h"

namespace rmsNormRope {
/**
 * @brief RmsNormNormal rmsNorm流程
 * @param outputLocal 输出tensor，[B * S1, H]
 * @param inputGm 输入tensor，[B * S1, H]，dtype支持fp32
 * @param gammaLocal 系数gamma [H]，dtype只支持bf16
 * @param shareTmpUb 临时buffer 所需空间[2 * cnt * sizeof(float) + ALIGN_BLOCK_SIZE]
          ALIGN_BLOCK_SIZE = 32Bytes, cnt = row * col
 * @param rmsNormScatterParams rms所需系数，包括
          reciprocal rmsnorm系数reciprocal
          epsilon rmsnorm系数epsilon
          row 处理的行数；预留参数，当前仅支持单个batch的处理，row为1，对应S1
          col 列数，对应H
 */
__aicore__ inline void RmsNormNormal(const LocalTensor<float> &outputLocal, const GlobalTensor<float> &inputGm,
    const LocalTensor<bfloat16_t> &gammaLocal, const LocalTensor<uint8_t> &shareTmpUb, RmsNormScatterParam &rmsNormScatterParams) {
    int64_t cnt = rmsNormScatterParams.col;
    LocalTensor<float> xFp32Local = shareTmpUb.ReinterpretCast<float>();

    // load input [1, col]
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(rmsNormScatterParams.col * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    DataCopyPad(xFp32Local, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Match Native's BF16 kv_a quant-matmul boundary while preserving the
    // FP32 graph ABI.  The temporary is covered by this fused kernel's shared
    // UB allocation.
    LocalTensor<bfloat16_t> xBf16Boundary =
        shareTmpUb[rmsNormScatterParams.col * sizeof(float)]
            .ReinterpretCast<bfloat16_t>();
    Cast(xBf16Boundary, xFp32Local, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    Cast(xFp32Local, xBf16Boundary, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

    RmsNormVF<float, bfloat16_t, float, float>(outputLocal, xFp32Local, gammaLocal, rmsNormScatterParams);
    AscendC::PipeBarrier<PIPE_V>();
}
}  // namespace rmsNormRope

#endif // MEGAKERNEL_RMS_NORM_SCATTER_IMPL_H
