#ifndef MEGAKERNEL_MATMUL_MXFP8_H
#define MEGAKERNEL_MATMUL_MXFP8_H

#include "matmul_mxfp8_split_k.h"

namespace matmulQuant {
template <typename T, typename O, typename S>
class MatmulQuant {
public:
    __aicore__ inline MatmulQuant(TPipe *pipe)
        : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ uint8_t *Out, __gm__ uint8_t *X, __gm__ uint8_t *W, __gm__ uint8_t *dequantScaleX, __gm__ uint8_t *dequantScaleW);
    __aicore__ inline void Process(const MMParams &mmPara);

private:
    __aicore__ inline void CubeBufferInit();

    // GM
    GlobalTensor<O> outGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<S> dequantScaleXGm_;
    GlobalTensor<S> dequantScaleWGm_;

    // L1/L0
    TPipe *pipe_;
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::B1> bBufL1_;
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
    MMBufParams bufParam_;
};

template <typename T, typename O, typename S>
__aicore__ inline void MatmulQuant<T, O, S>::Init(__gm__ uint8_t *Out, __gm__ uint8_t *X, __gm__ uint8_t *W, __gm__ uint8_t *dequantScaleX, __gm__ uint8_t *dequantScaleW) {
    outGm_.SetGlobalBuffer((__gm__ O *)Out);
    xGm_.SetGlobalBuffer((__gm__ T *)X);
    wGm_.SetGlobalBuffer((__gm__ T *)W);         // NZ
    dequantScaleXGm_.SetGlobalBuffer((__gm__ S *)dequantScaleX);
    dequantScaleWGm_.SetGlobalBuffer((__gm__ S *)dequantScaleW);
    CubeBufferInit();
}

template <typename T, typename O, typename S>
__aicore__ inline void MatmulQuant<T, O, S>::CubeBufferInit()
{
    // cube相关Buffer初始化
    pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
    pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);

    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
    bufParam_.aL1BufAddr = aBufL1_.GetBufferAddr(aBufL1_.Get<T>().GetBufferHandle());
    bufParam_.bL1BufAddr = bBufL1_.GetBufferAddr(bBufL1_.Get<T>().GetBufferHandle());

    pipe_->InitBuffer(aBufL0_, L0A_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(bBufL0_, L0B_PP_SIZE * 2); // 64K
    pipe_->InitBuffer(cBufL0_, L0C_PP_SIZE * 2); // 128K

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

    SetFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);

    bufParam_.aL0BufAddr = aBufL0_.GetBufferAddr(aBufL0_.Get<T>().GetBufferHandle());
    bufParam_.bL0BufAddr = bBufL0_.GetBufferAddr(bBufL0_.Get<T>().GetBufferHandle());
    bufParam_.cL0BufAddr = cBufL0_.GetBufferAddr(cBufL0_.Get<float>().GetBufferHandle());
}

template <typename T, typename O, typename S>
__aicore__ inline void MatmulQuant<T, O, S>::Process(const MMParams &mmPara) {
    uint32_t nInput = mmPara.n;
    uint32_t nL1SplitSize = mmPara.baseN;
    uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
    uint32_t subNL1SplitSize = nL1SplitSize;
    for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
        if (nL1 == nL1loops - 1) {
            subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
        }
        MatmulSplitK<T, O, S>(outGm_, xGm_, wGm_, mmPara, bufParam_, nL1 * nL1SplitSize, subNL1SplitSize,
            dequantScaleXGm_, dequantScaleWGm_);
    }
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

    WaitFlag<HardEvent::MTE1_MTE2>(SCALE_EVENT);
}
}  // namespace matmulQuant
#endif // MEGAKERNEL_MATMUL_MXFP8_H
