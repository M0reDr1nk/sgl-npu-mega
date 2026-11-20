#ifndef MEGAKERNEL_MATMUL_ROPE_H
#define MEGAKERNEL_MATMUL_ROPE_H

#include "matmul_rope_common.h"
#include "matmul_impl.h"
#include "rope_scatter_impl.h"

namespace matmulRope {
class Matmul {
public:
    __aicore__ inline Matmul(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *OutMatmul, __gm__ uint8_t *X, __gm__ uint8_t *W, __gm__ uint8_t *WorkSpace);
    __aicore__ inline void Process(MMParams &mmParam);

private:
    __aicore__ inline void CubeBufferInit();
    __aicore__ inline void VecBufferInit();
    __aicore__ inline void CastX(MMParams &mmParam);
    __aicore__ inline void MatmulQ(MMParams &mmParam);

    // GM
    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<bfloat16_t> wGm_;
    GlobalTensor<bfloat16_t> workSpaceGm_;

    // L1/L0
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> tmpBuffer_;
    LocalTensor<uint8_t> tmpLocal_;
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::B1> bBufL1_;
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
    MMBufParams bufParam_;
};

__aicore__ inline void Matmul::Init(__gm__ uint8_t *OutMatmul, __gm__ uint8_t *X, __gm__ uint8_t *W, __gm__ uint8_t *WorkSpace) {
    outGm_.SetGlobalBuffer((__gm__  bfloat16_t *)OutMatmul);
    xGm_.SetGlobalBuffer((__gm__ float *)X);
    wGm_.SetGlobalBuffer((__gm__ bfloat16_t *)W);
    workSpaceGm_.SetGlobalBuffer((__gm__ bfloat16_t *)WorkSpace);
    if ASCEND_IS_AIC {
        CubeBufferInit();
    } else {
        VecBufferInit();
    }
}

__aicore__ inline void Matmul::CubeBufferInit() {
    // cube相关Buffer初始化
    pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
    pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);

    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
    bufParam_.aL1BufAddr = aBufL1_.GetBufferAddr(aBufL1_.Get<bfloat16_t>().GetBufferHandle());
    bufParam_.bL1BufAddr = bBufL1_.GetBufferAddr(bBufL1_.Get<bfloat16_t>().GetBufferHandle());

    pipe_->InitBuffer(aBufL0_, L0A_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(bBufL0_, L0B_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(cBufL0_, L0C_PP_SIZE * 2); // 128K

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

    bufParam_.aL0BufAddr = aBufL0_.GetBufferAddr(aBufL0_.Get<bfloat16_t>().GetBufferHandle());
    bufParam_.bL0BufAddr = bBufL0_.GetBufferAddr(bBufL0_.Get<bfloat16_t>().GetBufferHandle());
    bufParam_.cL0BufAddr = cBufL0_.GetBufferAddr(cBufL0_.Get<float>().GetBufferHandle());
}

__aicore__ inline void Matmul::VecBufferInit() {
    pipe_->InitBuffer(tmpBuffer_, UB_SIZE);
    tmpLocal_ = tmpBuffer_.Get<uint8_t>();
}

__aicore__ inline void Matmul::Process(MMParams &mmParam) {
    if ASCEND_IS_AIC {
        MatmulQ(mmParam);
    }
    if ASCEND_IS_AIV {
        CastX(mmParam);
    }
    if ASCEND_IS_AIC {
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT1);

        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);

        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
    }
}

__aicore__ inline void Matmul::CastX(MMParams &mmParam) {
    Rectangle rectangleCastParams{
        (mmParam.stepM),        // numStepHead
        (mmParam.k),            // headSizeQc
        (mmParam.mInStride)     // headSizeQc + headSizeQr
    };

    int64_t workSpaceOffset = 0;
    int64_t xOffset = 0;
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < mmParam.bs; curVecTokenIdx++) {
        CastPerTokenQc(workSpaceGm_[workSpaceOffset], xGm_[xOffset], tmpLocal_,
            rectangleCastParams, mmParam.m);

        workSpaceOffset += mmParam.m * mmParam.k;
        xOffset += mmParam.tokenInStride;
    }
    CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC);
}

__aicore__ inline void Matmul::MatmulQ(MMParams &mmParam) {
    if (mmParam.k <= mmParam.baseK) {
        LoadL1B<bfloat16_t, DataFormat::ND, false>(wGm_, mmParam.n, mmParam.n, mmParam.k, mmParam.k, bufParam_);
        WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufParam_.bL1BufIter & 1u));
    }
    CrossCoreWaitFlag(FINISH_VEC);
    uint32_t outOffset = 0;
    uint32_t inOffset = 0;
    uint32_t wOffset = 0;
    if (mmParam.k <= mmParam.baseK) {
        for (int64_t i = 0; i < mmParam.m; i++) {
            if (i < 1) {
                MatmulFullLoad<bfloat16_t, bfloat16_t, true, true>(
                    outGm_[outOffset], workSpaceGm_[inOffset], wGm_[wOffset], mmParam,
                    bufParam_);
            } else {
                MatmulFullLoad<bfloat16_t, bfloat16_t, false, true>(
                    outGm_[outOffset], workSpaceGm_[inOffset], wGm_[wOffset], mmParam,
                    bufParam_);
            }
            outOffset += mmParam.mOutStride;
            inOffset += mmParam.k;
            wOffset += mmParam.n * mmParam.k;
        }
    } else {
        for (int64_t i = 0; i < mmParam.m; i++) {
            uint32_t nInput = mmParam.n;
            uint32_t nL1SplitSize = mmParam.baseN;
            uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
            uint32_t subNL1SplitSize = nL1SplitSize;
            for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
                if (nL1 == nL1loops - 1) {
                    subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
                }
                MatmulSplitK<bfloat16_t, bfloat16_t, float, false, false, false, DataFormat::ND>(
                    outGm_[outOffset], workSpaceGm_[inOffset], wGm_[wOffset], mmParam,
                    bufParam_, nL1 * nL1SplitSize, subNL1SplitSize);
            }
            outOffset += mmParam.mOutStride;
            inOffset += mmParam.k;
            wOffset += mmParam.n * mmParam.k;
        }
    }
}

class RopeScatter {
public:
    __aicore__ inline RopeScatter(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *OutRope, __gm__ uint8_t *X, __gm__ uint8_t *Sin, __gm__ uint8_t *Cos, uint32_t Bs, uint32_t Row, uint32_t Col);
    __aicore__ inline void Process(RopeScatterParams &ropeScatterParam);

private:
    __aicore__ inline void VecBufferInit(uint32_t Bs, uint32_t Row, uint32_t Col);

    // GM
    GlobalTensor<bfloat16_t> OutRopeGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<bfloat16_t> sinGm_;
    GlobalTensor<bfloat16_t> cosGm_;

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

__aicore__ inline void RopeScatter::Init(__gm__ uint8_t *OutRope, __gm__ uint8_t *X, __gm__ uint8_t *Sin, __gm__ uint8_t *Cos, uint32_t Bs, uint32_t Row, uint32_t Col) {
    OutRopeGm_.SetGlobalBuffer((__gm__ bfloat16_t *)OutRope);
    xGm_.SetGlobalBuffer((__gm__ float *)X);
    sinGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Sin);
    cosGm_.SetGlobalBuffer((__gm__ bfloat16_t *)Cos);
    VecBufferInit(Bs, Row, Col);
}

__aicore__ inline void RopeScatter::VecBufferInit(uint32_t Bs, uint32_t Row, uint32_t Col) {
    pipe_->InitBuffer(outLocalBuffer_, Row * Col * sizeof(bfloat16_t));
    outLocal_ = outLocalBuffer_.Get<bfloat16_t>();
    pipe_->InitBuffer(sinBuffer_, Bs * Col * sizeof(float));
    sinLocal_ = sinBuffer_.Get<float>();
    pipe_->InitBuffer(cosBuffer_, Bs * Col * sizeof(float));
    cosLocal_ = cosBuffer_.Get<float>();
    pipe_->InitBuffer(tmpBuffer_, Bs * Col * sizeof(bfloat16_t) * 2 + 5 * Col * sizeof(float));
    tmpLocal_ = tmpBuffer_.Get<uint8_t>();
}

__aicore__ inline void RopeScatter::Process(RopeScatterParams &ropeScatterParam) {
    GatherSinCos<bfloat16_t, float>(cosLocal_, sinLocal_, cosGm_, sinGm_, 0, ropeScatterParam.bs, tmpLocal_, ropeScatterParam.row, ropeScatterParam.col);
    int64_t offset = ropeScatterParam.bs * ropeScatterParam.col * sizeof(bfloat16_t) * 2;
    Rectangle rectangle{
        ropeScatterParam.row,                       // row
        ropeScatterParam.col,                       // col
        ropeScatterParam.rowStride                  // stride
    };
    DataCopyParams copyParams{
        static_cast<uint16_t>(ropeScatterParam.row),
        static_cast<uint16_t>(ropeScatterParam.col * sizeof(bfloat16_t) / 32U),
        0, static_cast<uint16_t>((ropeScatterParam.rowOutStride - ropeScatterParam.col) * sizeof(bfloat16_t) / 32U)};
    for (uint32_t curTokenIndex = 0; curTokenIndex < ropeScatterParam.bs; ++curTokenIndex) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); // wait for vector operations to finish

        LocalTensor<float> cosLocal;
        LocalTensor<float> sinLocal;
        cosLocal = cosLocal_[ropeScatterParam.col * curTokenIndex];
        sinLocal = sinLocal_[ropeScatterParam.col * curTokenIndex];
        LocalTensor<uint8_t> tmpLocal;
        tmpLocal = tmpLocal_[offset];
        // rope
        RotaryPosEmbPerTensor<float, float, bfloat16_t, false>(
            outLocal_, xGm_[curTokenIndex * ropeScatterParam.tokenInStride], cosLocal, sinLocal, tmpLocal,
            rectangle);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(OutRopeGm_[curTokenIndex * ropeScatterParam.tokenOutStride], outLocal_, copyParams);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
} // namespace matmulRope

#endif // MEGAKERNEL_MATMUL_ROPE_H
