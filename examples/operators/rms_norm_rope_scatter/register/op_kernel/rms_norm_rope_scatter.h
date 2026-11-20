#ifndef MEGAKERNEL_RMS_NORM_ROPE_SCATTER_H
#define MEGAKERNEL_RMS_NORM_ROPE_SCATTER_H

#include "rms_norm_scatter_impl.h"
#include "rope_scatter_impl.h"
#include "vf/vf_per_tile_quant.h"

namespace rmsNormRope {
class RmsNormPerTileQuantScatter {
public:
    __aicore__ inline RmsNormPerTileQuantScatter(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *OutKv, __gm__ uint8_t *X, __gm__ uint8_t *Gamma, __gm__ uint8_t *InKv, __gm__ uint8_t *CacheIndex, uint32_t Col);
    __aicore__ inline void Process(RmsNormScatterParam &rmsNormScatterParams, PerTileQuantParams &perTileQuantParams);

private:
    __aicore__ inline void VecBufferInit(uint32_t Col);

    // GM
    GlobalTensor<FP8E4M3> outKvGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<bfloat16_t> gammaGm_;
    GlobalTensor<int64_t> cacheIndexGm_;

    // UB
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> outLocalBuffer_;
    TBuf<TPosition::VECCALC> rmsNormOutBuffer_;
    TBuf<TPosition::VECCALC> gammaBuffer_;
    TBuf<TPosition::VECCALC> tmpBuffer_;
    LocalTensor<FP8E4M3> outLocal_;
    LocalTensor<float> rmsNormOutLocal_;
    LocalTensor<bfloat16_t> gammaLocal_;
    LocalTensor<uint8_t> tmpLocal_;
};

__aicore__ inline void RmsNormPerTileQuantScatter::Init(__gm__ uint8_t *OutKv, __gm__ uint8_t *X, __gm__ uint8_t *Gamma, __gm__ uint8_t *InKv, __gm__ uint8_t *CacheIndex, uint32_t Col) {
    outKvGm_.SetGlobalBuffer((__gm__ FP8E4M3 *)OutKv);
    xGm_.SetGlobalBuffer((__gm__ float *)X);
    gammaGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Gamma);
    cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t *)CacheIndex);
    VecBufferInit(Col);
}

__aicore__ inline void RmsNormPerTileQuantScatter::VecBufferInit(uint32_t Col) {
    pipe_->InitBuffer(outLocalBuffer_, 656);
    outLocal_ = outLocalBuffer_.Get<FP8E4M3>();
    pipe_->InitBuffer(rmsNormOutBuffer_, Col * sizeof(float));
    rmsNormOutLocal_ = rmsNormOutBuffer_.Get<float>();
    pipe_->InitBuffer(gammaBuffer_, Col * sizeof(bfloat16_t));
    gammaLocal_ = gammaBuffer_.Get<bfloat16_t>();
    pipe_->InitBuffer(tmpBuffer_, Col * sizeof(float));
    tmpLocal_ = tmpBuffer_.Get<uint8_t>();
}

__aicore__ inline void RmsNormPerTileQuantScatter::Process(RmsNormScatterParam &rmsNormScatterParams, PerTileQuantParams &perTileQuantParams) {
    DataCopy(gammaLocal_, gammaGm_, rmsNormScatterParams.col * sizeof(bfloat16_t));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t row = 0; row < rmsNormScatterParams.row; ++row) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); // wait for vector operations to finish

        // rms_norm
        RmsNormNormal(rmsNormOutLocal_, xGm_[row * rmsNormScatterParams.rowStride], gammaLocal_, tmpLocal_, rmsNormScatterParams);
        AscendC::DataSyncBarrier<MemDsbT::UB>();
        // Native packs the latent cache by first materializing the RMSNorm
        // result as BF16 and then invoking per-128 dynamic FP8 quantization.
        // Reuse the RMSNorm scratch buffer after the normalization has
        // completed so the fused operator observes the same BF16 rounding.
        LocalTensor<bfloat16_t> rmsNormBf16Local =
            tmpLocal_.ReinterpretCast<bfloat16_t>();
        Cast(rmsNormBf16Local, rmsNormOutLocal_, RoundMode::CAST_RINT,
            rmsNormScatterParams.col);
        AscendC::PipeBarrier<PIPE_V>();
        // per_tile
        QuantPerTileVF<bfloat16_t, float, FP8E4M3>(outLocal_, rmsNormBf16Local, outLocal_[rmsNormScatterParams.col].template ReinterpretCast<float>(), perTileQuantParams.row,
            perTileQuantParams.col, perTileQuantParams.tileSize);
        AscendC::PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        int64_t paTokenIndex = cacheIndexGm_(row);
        // update kv_cache
        DataCopy(outKvGm_[paTokenIndex * rmsNormScatterParams.dTileSize], outLocal_, rmsNormScatterParams.col);
        uint32_t tileNum = rmsNormScatterParams.col / perTileQuantParams.tileSize;
        LocalTensor<FP8E4M3> quantScaleTensor =
            outLocal_[rmsNormScatterParams.col].template ReinterpretCast<FP8E4M3>();
        DataCopyParams dataCopyParams{1, static_cast<uint16_t>(tileNum * sizeof(float)), 0, 0};
        // update kv_scale_cache
        DataCopyPad(outKvGm_[paTokenIndex * rmsNormScatterParams.dTileSize + rmsNormScatterParams.scaleOffset], quantScaleTensor, dataCopyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

class RopeScatter {
public:
    __aicore__ inline RopeScatter(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *OutKr, __gm__ uint8_t *X, __gm__ uint8_t *Sin, __gm__ uint8_t *Cos, __gm__ uint8_t *InKr, __gm__ uint8_t *CacheIndex, uint32_t row, uint32_t Col);
    __aicore__ inline void Process(RopeScatterParams &ropeScatterParam);

private:
    __aicore__ inline void VecBufferInit(uint32_t row, uint32_t Col);

    // GM
    GlobalTensor<bfloat16_t> outKrGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<bfloat16_t> sinGm_;
    GlobalTensor<bfloat16_t> cosGm_;
    GlobalTensor<int64_t> cacheIndexGm_;

    // UB
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> outLocalBuffer_;
    TBuf<TPosition::VECCALC> sinBuffer_;
    TBuf<TPosition::VECCALC> cosBuffer_;
    TBuf<TPosition::VECCALC> tmpBuffer_;
    LocalTensor<bfloat16_t> outLocal_;
    LocalTensor<float> sinLocal_;
    LocalTensor<float> cosLocal_;
    LocalTensor<uint8_t> tmpLocal_;
};

__aicore__ inline void RopeScatter::Init(__gm__ uint8_t *OutKr, __gm__ uint8_t *X, __gm__ uint8_t *Sin, __gm__ uint8_t *Cos, __gm__ uint8_t *InKr, __gm__ uint8_t *CacheIndex, uint32_t row, uint32_t Col) {
    outKrGm_.SetGlobalBuffer((__gm__ bfloat16_t *)OutKr);
    xGm_.SetGlobalBuffer((__gm__ float *)X);
    sinGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Sin);
    cosGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Cos);
    cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t *)CacheIndex);
    VecBufferInit(row, Col);
}

__aicore__ inline void RopeScatter::VecBufferInit(uint32_t row, uint32_t Col) {
    pipe_->InitBuffer(outLocalBuffer_, Col * sizeof(bfloat16_t));
    outLocal_ = outLocalBuffer_.Get<bfloat16_t>();
    pipe_->InitBuffer(sinBuffer_, row * Col * sizeof(float));
    sinLocal_ = sinBuffer_.Get<float>();
    pipe_->InitBuffer(cosBuffer_, row * Col * sizeof(float));
    cosLocal_ = cosBuffer_.Get<float>();
    pipe_->InitBuffer(tmpBuffer_, row * Col * sizeof(bfloat16_t) * 2 + 5 * Col * sizeof(float));
    tmpLocal_ = tmpBuffer_.Get<uint8_t>();
}

__aicore__ inline void RopeScatter::Process(RopeScatterParams &ropeScatterParam) {
    GatherSinCos<bfloat16_t, float>(cosLocal_, sinLocal_, cosGm_, sinGm_, 0, ropeScatterParam.row, tmpLocal_, ropeScatterParam.row, ropeScatterParam.col);
    int64_t offset = ropeScatterParam.row * ropeScatterParam.col * sizeof(bfloat16_t) * 2;
    for (uint32_t row = 0; row < ropeScatterParam.row; ++row) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); // wait for vector operations to finish

        LocalTensor<float> cosLocal;
        LocalTensor<float> sinLocal;
        cosLocal = cosLocal_[ropeScatterParam.col * row];
        sinLocal = sinLocal_[ropeScatterParam.col * row];
        LocalTensor<uint8_t> tmpLocal;
        tmpLocal = tmpLocal_[offset];
        // rope
        RotaryPosEmbPerTensor<float, float, bfloat16_t, false>(
            outLocal_, xGm_[row * ropeScatterParam.rowStride], cosLocal, sinLocal, tmpLocal,
            ropeScatterParam);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        int64_t paTokenIndex = cacheIndexGm_(row);
        // update kr_cache
        // outKrGm_ is a bfloat16 tensor, while dTileSize is expressed in
        // bytes (the packed cache row is 656 bytes).  Convert the row stride
        // to BF16 elements; using dTileSize directly doubles the byte stride
        // and leaves the expected RoPE cache row unwritten.
        DataCopy(outKrGm_[paTokenIndex * (ropeScatterParam.dTileSize / sizeof(bfloat16_t))],
            outLocal_, ropeScatterParam.col);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
}  // namespace rmsNormRope
#endif // MEGAKERNEL_RMS_NORM_ROPE_SCATTER_H
