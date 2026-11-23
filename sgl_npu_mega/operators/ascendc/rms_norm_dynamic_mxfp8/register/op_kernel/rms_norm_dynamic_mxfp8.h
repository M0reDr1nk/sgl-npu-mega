#ifndef MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_H
#define MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_H

#include "rms_norm_dynamic_mxfp8_impl.h"

namespace rmsNormDynamicMxQuant {
class RmsNormDynamicMxfp8 {
public:
    __aicore__ inline RmsNormDynamicMxfp8(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *Out, __gm__ uint8_t *OutScale, __gm__ uint8_t *X, __gm__ uint8_t *Gamma, uint32_t Row, uint32_t Col);
    __aicore__ inline void Process(RmsNormParam &rmsNormParams);

private:
    __aicore__ inline void VecBufferInit(uint32_t Row, uint32_t Col);

    // GM
    GlobalTensor<FP8E4M3> outGm_;
    GlobalTensor<FP8E8M0> outScaleGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<bfloat16_t> gammaGm_;

    // UB
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> outBuffer_;
    TBuf<TPosition::VECCALC> outScaleBuffer_;
    TBuf<TPosition::VECCALC> gammaBuffer_;
    TBuf<TPosition::VECCALC> tmpBuffer_;
    LocalTensor<FP8E4M3> outLocal_;
    LocalTensor<FP8E8M0> outScaleLocal_;
    LocalTensor<bfloat16_t> gammaLocal_;
    LocalTensor<uint8_t> tmpLocal_;
};

__aicore__ inline void RmsNormDynamicMxfp8::Init(__gm__ uint8_t *Out, __gm__ uint8_t *OutScale, __gm__ uint8_t *X, __gm__ uint8_t *Gamma, uint32_t Row, uint32_t Col) {
    outGm_.SetGlobalBuffer((__gm__ FP8E4M3 *)Out);
    outScaleGm_.SetGlobalBuffer((__gm__ FP8E8M0 *)OutScale);
    xGm_.SetGlobalBuffer((__gm__ float *)X);
    gammaGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Gamma);
    VecBufferInit(Row, Col);
}

__aicore__ inline void RmsNormDynamicMxfp8::VecBufferInit(uint32_t Row, uint32_t Col) {
    pipe_->InitBuffer(outBuffer_, Col);  // [1, 2048] fp8e4m3
    outLocal_ = outBuffer_.Get<FP8E4M3>();
    pipe_->InitBuffer(outScaleBuffer_, (Row + 1) * Col / FP8_E4M3_BLOCK_SIZE);  // 计算时以uint16计算
    outScaleLocal_ = outScaleBuffer_.Get<FP8E8M0>();
    pipe_->InitBuffer(gammaBuffer_, Col * sizeof(bfloat16_t));  // [1, 2048] bf16
    gammaLocal_ = gammaBuffer_.Get<bfloat16_t>();
    pipe_->InitBuffer(tmpBuffer_, Col * sizeof(float) * 2);
    tmpLocal_ = tmpBuffer_.Get<uint8_t>();
}

__aicore__ inline void RmsNormDynamicMxfp8::Process(RmsNormParam &rmsNormParams) {
    uint64_t outScaleStride = rmsNormParams.col / FP8_E4M3_BLOCK_SIZE;
    DataCopy(gammaLocal_, gammaGm_, rmsNormParams.col * sizeof(bfloat16_t));
    for (uint32_t row = 0; row < rmsNormParams.row; ++row) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); // wait for vector operations to finish

        RmsNormDynamicMxfp8Quant(outLocal_, outScaleLocal_[row * outScaleStride],
            xGm_[row * rmsNormParams.col], gammaLocal_, tmpLocal_, rmsNormParams);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm_[row * rmsNormParams.col], outLocal_, rmsNormParams.col);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(outScaleGm_, outScaleLocal_, rmsNormParams.row * rmsNormParams.col / FP8_E4M3_BLOCK_SIZE);
}
}  // namespace rmsNormDynamicMxQuant
#endif // MEGAKERNEL_RMS_NORM_DYNAMIC_MXFP8_H
