/**
 * dynamic_mx_quant kernel — TailAxis path (blockSize=32, axis=-1, scaleAlg=0).
 * Mirrors ops-nn DynamicMxQuantTailAxisFP8<bfloat16_t, fp8_e4m3fn_t, 0> exactly.
 * Uses AscendC::Reg:: API with TBuf and 3-phase compute.
 */

#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../dynamic_mx_quant_tiling_data.h"

using namespace AscendC;

// ---- Constants from ops-nn dynamic_mx_quant_common.h ----
constexpr uint16_t MAX_EXP_FOR_BF16      = 0x7F80;
constexpr uint16_t BF16_EXP_BIAS         = 0x7F00;
constexpr uint16_t FP8_E4M3_MAX_EXP_V    = 0x0400;
constexpr int16_t  SHR_NUM_FOR_BF16      = 7;
constexpr uint16_t MAX_EXP_FOR_FP8       = 0x00FF;
constexpr uint16_t NAN_CUSTOMIZATION     = 0x7F81;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr uint16_t INVALID_FLOAT16       = 0x7C00;
constexpr uint32_t FP8_E4M3_MAX          = 0x3B124925; // 1/448 in float32
constexpr uint32_t MAN_MASK_FLOAT        = 0x007FFFFF;
constexpr uint32_t MAX_EXP_FOR_FP32      = 0x7F800000;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS  = 0x00007F00;
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007F81;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000FF;
constexpr uint32_t NUMBER_ZERO           = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR  = 0x000000FE;
constexpr uint32_t NUMBER_HALF           = 0x00400000;

constexpr int64_t DIGIT_ZERO  = 0;
constexpr int64_t DIGIT_ONE   = 1;
constexpr int64_t DIGIT_TWO   = 2;
constexpr int64_t DIGIT_EIGHT = 8;
constexpr int64_t DB_BUFFER    = 2;
constexpr int64_t MODE_RINT    = 4;
constexpr uint16_t OUT_ELE_NUM_ONE_BLK_FP8 = 32;

#define FLOAT_OVERFLOW_MODE_CTRL 60

// ---- Helper aliases for brevity (matching ops-nn style) ----
template <typename T> using RegTensor = Reg::RegTensor<T>;
using MaskReg    = Reg::MaskReg;
using UnalignReg = Reg::UnalignReg;

// ============================================================================
// DynamicMxQuantOp — mirrors DynamicMxQuantTailAxisFP8<bfloat16_t, fp8_e4m3fn_t, 0>
// ============================================================================
class DynamicMxQuantOp {
public:
    __aicore__ inline void Init(
        __gm__ bfloat16_t *x, __gm__ uint8_t *y, __gm__ uint8_t *mxScale,
        const TileOps::DynamicMxQuantTilingData *tilingData,
        uint16_t tId);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const TileOps::DynamicMxQuantTilingData *td);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();
    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
        int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void Compute(int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
        int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum);
    __aicore__ inline void ComputeMaxExpOCP(__ubuf__ bfloat16_t *xLocalAddr,
        __ubuf__ uint16_t *maxExpAddr, uint16_t LoopNum2VF);
    __aicore__ inline void ComputeScaleOCP(__ubuf__ uint16_t *maxExpAddr,
        __ubuf__ uint16_t *scaleLocalAddr, __ubuf__ uint16_t *recipScaleLocalAddr,
        uint16_t LoopNum1VF, uint32_t totalScaleInUB);
    __aicore__ inline void ComputeData(__ubuf__ bfloat16_t *xLocalAddr,
        __ubuf__ uint16_t *recipScaleLocalAddr, __ubuf__ int8_t *yLocalAddr,
        uint16_t LoopNum2VF);

    // ---- Data members (matching ops-nn DynamicMxQuantTailAxisFP8) ----
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    GlobalTensor<bfloat16_t> xGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    GlobalTensor<uint8_t> yGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue_;
    GlobalTensor<uint8_t> scaleGm_;
    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> recipScaleBuffer_;

    int64_t roundMode_ = 0;
    int64_t blockSize_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t rowTileNum_ = 0;
    int64_t colTileNum_ = 0;
    int64_t rowNum_ = 1;
    int64_t colNum_ = 1;
    int64_t colNormalBlockNum_ = 0;
    int64_t colTailLen_ = 0;
    int64_t rowNormalBlockNum_ = 0;
    int64_t rowTailLen_ = 0;
    int64_t maxUbBlockNum_ = 0;

    // GM params
    int64_t coreIdx_ = 0;
    int64_t coreColIdx_ = 0;
    int64_t coreRowIdx_ = 0;
    int64_t xGmOffset_ = 0;
    int64_t scaleGmOffet_ = 0;
    int64_t scaleColNum_ = 0;

    // UB params
    int64_t ubFactorColNum_ = 0;
    int64_t ubFactorCol32BlockNum_ = 0;
    int64_t ubFactorRow1BlockNum_ = 0;
    int64_t ubFactorColLoopNum_ = 0;
    int64_t ubFactorRowLoopNum_ = 0;
    int64_t ubFactorColNormalBlockNum_ = 0;
    int64_t ubFactorColTailBlockNum_ = 0;
    int64_t ubFactorColNormalBlockLen_ = 0;
    int64_t ubFactorColTailBlockLen_ = 0;
    int64_t ubFactorRowNormalBlockNum_ = 0;
    int64_t ubFactorRowTailBlockNum_ = 0;

    uint16_t f8Emax_ = 0;
};

// ========================================================================
// ParseTilingData (exact copy from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::ParseTilingData(
    const TileOps::DynamicMxQuantTilingData *td)
{
    roundMode_ = td->roundMode;
    blockSize_ = td->blockSize;
    totalCoreNum_ = td->totalCoreNum;
    usedCoreNum_ = td->usedCoreNum;
    rowTileNum_ = td->rowTileNum;
    colTileNum_ = td->colTileNum;
    rowNum_ = td->rowNum;
    colNum_ = td->colNum;
    colNormalBlockNum_ = td->colNormalBlockNum;
    colTailLen_ = td->colTailLen;
    rowNormalBlockNum_ = td->rowNormalBlockNum;
    rowTailLen_ = td->rowTailLen;
    maxUbBlockNum_ = td->maxUbBlockNum;
    f8Emax_ = FP8_E4M3_MAX_EXP_V;
}

// ========================================================================
// GetGmParams (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::GetGmParams()
{
    // coreIdx_ is set from tId in Init — use that instead of GetBlockIdx()
    // so mk_impl can dispatch multiple tiles per core correctly.
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;
    xGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * DIGIT_ONE * colNum_
               + coreColIdx_ * colNormalBlockNum_ * DIGIT_EIGHT * blockSize_;
    int64_t blocks = (colNum_ + blockSize_ - 1) / blockSize_;
    scaleColNum_ = ((blocks + DIGIT_TWO - 1) / DIGIT_TWO) * DIGIT_TWO;
    scaleGmOffet_ = coreRowIdx_ * rowNormalBlockNum_ * DIGIT_ONE * scaleColNum_
                  + coreColIdx_ * colNormalBlockNum_ * DIGIT_EIGHT;
}

// ========================================================================
// GetUbParams (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::GetUbParams()
{
    if (coreColIdx_ == colTileNum_ - 1) {
        ubFactorCol32BlockNum_ = (colTailLen_ + blockSize_ - 1) / blockSize_;
        ubFactorColNum_ = colTailLen_;
    } else {
        ubFactorCol32BlockNum_ = colNormalBlockNum_ * DIGIT_EIGHT;
        ubFactorColNum_ = ubFactorCol32BlockNum_ * blockSize_;
    }

    if (coreRowIdx_ == rowTileNum_ - 1) {
        ubFactorRow1BlockNum_ = (rowTailLen_ + DIGIT_ONE - 1) / DIGIT_ONE;
    } else {
        ubFactorRow1BlockNum_ = rowNormalBlockNum_ * DIGIT_ONE;
    }

    ubFactorColLoopNum_ = (ubFactorCol32BlockNum_ + maxUbBlockNum_ - 1) / maxUbBlockNum_;
    ubFactorColNormalBlockNum_ = (ubFactorCol32BlockNum_ + ubFactorColLoopNum_ - 1) / ubFactorColLoopNum_;
    ubFactorColNormalBlockNum_ = ((ubFactorColNormalBlockNum_ + DIGIT_TWO - 1) / DIGIT_TWO) * DIGIT_TWO;
    ubFactorColTailBlockNum_ = ubFactorCol32BlockNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockNum_;
    ubFactorColNormalBlockLen_ = ubFactorColNormalBlockNum_ * blockSize_;
    ubFactorColTailBlockLen_ = ubFactorColNum_ - (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockLen_;

    ubFactorRowNormalBlockNum_ = maxUbBlockNum_ / ubFactorColNormalBlockNum_;
    ubFactorRowLoopNum_ = (ubFactorRow1BlockNum_ + ubFactorRowNormalBlockNum_ - 1) / ubFactorRowNormalBlockNum_;
    ubFactorRowNormalBlockNum_ = (ubFactorRow1BlockNum_ + ubFactorRowLoopNum_ - 1) / ubFactorRowLoopNum_;
    ubFactorRowTailBlockNum_ = ubFactorRow1BlockNum_ - (ubFactorRowLoopNum_ - DIGIT_ONE) * ubFactorRowNormalBlockNum_;
}

// ========================================================================
// Init (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::Init(
    __gm__ bfloat16_t *x, __gm__ uint8_t *y, __gm__ uint8_t *mxScale,
    const TileOps::DynamicMxQuantTilingData *tilingData,
    uint16_t tId)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);

    coreIdx_ = tId;  // use tId from mk_impl dispatch instead of GetBlockIdx()
    ParseTilingData(tilingData);
    GetGmParams();
    GetUbParams();

    pipe_.InitBuffer(inQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(bfloat16_t));
    pipe_.InitBuffer(outQueue_, DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(uint8_t));
    pipe_.InitBuffer(mxScaleQueue_, DB_BUFFER, maxUbBlockNum_ * sizeof(uint8_t));
    pipe_.InitBuffer(maxExpBuffer_, maxUbBlockNum_ * sizeof(uint16_t));
    pipe_.InitBuffer(recipScaleBuffer_, maxUbBlockNum_ * sizeof(uint16_t));

    xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x + xGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset_);
    scaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + scaleGmOffet_);
}

// ========================================================================
// Process (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::Process()
{
    if (coreIdx_ >= usedCoreNum_) return;

    int64_t dim0LoopIdx = 0;
    int64_t dim1LoopIdx = 0;
    for (dim0LoopIdx = 0; dim0LoopIdx < ubFactorRowLoopNum_ - 1; dim0LoopIdx++) {
        for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
            CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
            Compute(ubFactorRowNormalBlockNum_, ubFactorColNormalBlockNum_);
            CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
        }
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
        Compute(ubFactorRowNormalBlockNum_, ubFactorColTailBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowNormalBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
    }
    for (dim1LoopIdx = 0; dim1LoopIdx < ubFactorColLoopNum_ - 1; dim1LoopIdx++) {
        CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
        Compute(ubFactorRowTailBlockNum_, ubFactorColNormalBlockNum_);
        CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColNormalBlockLen_, ubFactorColNormalBlockNum_);
    }
    CopyIn(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
    Compute(ubFactorRowTailBlockNum_, ubFactorColTailBlockNum_);
    CopyOut(dim0LoopIdx, dim1LoopIdx, ubFactorRowTailBlockNum_, ubFactorColTailBlockLen_, ubFactorColTailBlockNum_);
}

// ========================================================================
// CopyIn (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum)
{
    int64_t scaleIsNotOdd = ubFactorColBlockNum % DIGIT_TWO;

    LocalTensor<bfloat16_t> xLocal = inQueue_.AllocTensor<bfloat16_t>();
    if (scaleIsNotOdd != 0) {
        Duplicate<bfloat16_t>(xLocal, static_cast<bfloat16_t>(0), maxUbBlockNum_ * blockSize_);
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }

    DataCopyExtParams copyInParamX = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(ubFactorColNum * sizeof(bfloat16_t)),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(bfloat16_t)),
        static_cast<uint32_t>(scaleIsNotOdd * DIGIT_TWO),
        static_cast<uint32_t>(0)
    };

    int64_t padRightNumTmp = (ubFactorColNum % 32 > 16) ? (32 - ubFactorColNum % 32) : 16;
    int64_t padRightNum = (ubFactorColNum % 32 == 0) ? 0 : padRightNumTmp;
    DataCopyPadExtParams<bfloat16_t> padParams_ = {
        true, static_cast<uint8_t>(0), static_cast<uint8_t>(padRightNum), static_cast<bfloat16_t>(0)};
    int64_t offset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_
                   + dim1LoopIdx * ubFactorColNormalBlockLen_;

    DataCopyPad(xLocal, xGm_[offset], copyInParamX, padParams_);
    inQueue_.EnQue(xLocal);
}

// ========================================================================
// CopyOut (from ops-nn, FP8 output variant)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t ubFactorRowNum, int64_t ubFactorColNum, int64_t ubFactorColBlockNum)
{
    LocalTensor<uint8_t> scaleLocal = mxScaleQueue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> yLocal = outQueue_.DeQue<uint8_t>();
    int64_t scaleIsNotOdd = ubFactorColBlockNum % DIGIT_TWO;

    DataCopyExtParams copyOutParamY = {
        static_cast<uint16_t>(ubFactorRowNum),
        static_cast<uint32_t>(ubFactorColNum * sizeof(uint8_t)),
        static_cast<uint32_t>(scaleIsNotOdd),
        static_cast<uint32_t>((colNum_ - ubFactorColNum) * sizeof(uint8_t)),
        static_cast<uint32_t>(0)
    };

    int64_t offset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * colNum_
                   + dim1LoopIdx * ubFactorColNormalBlockLen_;
    DataCopyPad(yGm_[offset], yLocal, copyOutParamY);

    DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
    copyOutParamScale.blockCount = ubFactorRowNum;
    copyOutParamScale.blockLen = ubFactorColBlockNum + scaleIsNotOdd;
    copyOutParamScale.srcStride = 0;
    copyOutParamScale.dstStride = scaleColNum_ - copyOutParamScale.blockLen;

    int64_t scaleOffset = dim0LoopIdx * ubFactorRowNormalBlockNum_ * scaleColNum_
                        + dim1LoopIdx * ubFactorColNormalBlockNum_;
    DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm_[scaleOffset], scaleLocal, copyOutParamScale);

    outQueue_.FreeTensor(yLocal);
    mxScaleQueue_.FreeTensor(scaleLocal);
}

// ========================================================================
// Compute (from ops-nn)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::Compute(
    int64_t ubFactorRowBlockNum, int64_t ubFactorColBlockNum)
{
    ubFactorColBlockNum = ((ubFactorColBlockNum + DIGIT_TWO - 1) / DIGIT_TWO) * DIGIT_TWO;
    uint32_t totalBlockNum = ubFactorRowBlockNum * ubFactorColBlockNum;

    // elementAfterReduce_ = platform::GetVRegSize() / platform::GetUbBlockSize()
    constexpr uint16_t elementAfterReduce = AscendC::VECTOR_REG_WIDTH / 32;
    constexpr uint16_t vfLen16 = AscendC::VECTOR_REG_WIDTH / sizeof(uint16_t);
    constexpr uint16_t vfLen32 = AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);

    uint16_t LoopNum2VF = (static_cast<uint16_t>(totalBlockNum) + elementAfterReduce - 1) / elementAfterReduce;
    uint16_t LoopNum1VF = (static_cast<uint16_t>(totalBlockNum) + vfLen16 - 1) / vfLen16;

    LocalTensor<bfloat16_t> xLocal = inQueue_.DeQue<bfloat16_t>();
    LocalTensor<uint16_t> scaleLocal = mxScaleQueue_.AllocTensor<uint16_t>();
    LocalTensor<int8_t> yLocal = outQueue_.AllocTensor<int8_t>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> recipScaleLocal = recipScaleBuffer_.Get<uint16_t>();

    auto xLocalAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(xLocal.GetPhyAddr());
    auto scaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(scaleLocal.GetPhyAddr());
    auto yLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(yLocal.GetPhyAddr());
    auto maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    auto recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());

    // scaleAlg=0: OCP path
    ComputeMaxExpOCP(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
    maxExpLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    ComputeScaleOCP(maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr, LoopNum1VF, totalBlockNum);
    xLocalAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(xLocal.GetPhyAddr());
    recipScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(recipScaleLocal.GetPhyAddr());
    ComputeData(xLocalAddr, recipScaleLocalAddr, yLocalAddr, LoopNum2VF);

    inQueue_.FreeTensor(xLocal);
    mxScaleQueue_.EnQue(scaleLocal);
    outQueue_.EnQue(yLocal);
}

// ========================================================================
// ComputeMaxExpOCP (exact copy from ops-nn, BF16 input)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::ComputeMaxExpOCP(
    __ubuf__ bfloat16_t *xLocalAddr, __ubuf__ uint16_t *maxExpAddr, uint16_t LoopNum2VF)
{
    constexpr uint16_t vfLen16Double = AscendC::VECTOR_REG_WIDTH / sizeof(uint16_t) * 2;
    constexpr uint16_t elementAfterReduce = AscendC::VECTOR_REG_WIDTH / 32;

    __VEC_SCOPE__
    {
        RegTensor<bfloat16_t> vdExp0;
        RegTensor<bfloat16_t> vdExp1;
        RegTensor<uint16_t> vdMaxExp;
        RegTensor<uint16_t> vdExpExtract0;
        RegTensor<uint16_t> vdExpExtract1;

        RegTensor<uint16_t> expMaskBF16;
        Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);

        MaskReg Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        UnalignReg ureg;

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xLocalAddr, vfLen16Double);

            Reg::And(vdExpExtract0, (RegTensor<uint16_t>&)vdExp0, expMaskBF16, Mask);
            Reg::And(vdExpExtract1, (RegTensor<uint16_t>&)vdExp1, expMaskBF16, Mask);

            Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);

            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, ureg, elementAfterReduce);
        }
        Reg::StoreUnAlignPost(maxExpAddr, ureg, 0);
    }
}

// ========================================================================
// ComputeScaleOCP (exact copy from ops-nn, FP8_E4M3FN)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::ComputeScaleOCP(
    __ubuf__ uint16_t *maxExpAddr,
    __ubuf__ uint16_t *scaleLocalAddr,
    __ubuf__ uint16_t *recipScaleLocalAddr,
    uint16_t LoopNum1VF, uint32_t totalScaleInUB)
{
    constexpr uint16_t vfLen16 = AscendC::VECTOR_REG_WIDTH / sizeof(uint16_t);
    constexpr uint16_t vfLen32 = AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);

    __VEC_SCOPE__
    {
        RegTensor<uint16_t> vdMaxExp;
        RegTensor<uint16_t> sharedExp;
        RegTensor<uint16_t> scaleValue;
        RegTensor<uint16_t> halfScale;

        RegTensor<uint16_t> expMask;
        Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        RegTensor<uint16_t> maxExpValue;
        Reg::Duplicate(maxExpValue, f8Emax_);
        RegTensor<uint16_t> scaleBias;
        Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
        RegTensor<uint16_t> fp8NanRegTensor;
        Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        RegTensor<uint16_t> zeroRegTensor;
        Reg::Duplicate(zeroRegTensor, 0);
        RegTensor<uint16_t> nanRegTensor;
        Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        RegTensor<uint16_t> specialExpRegTensor;
        Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);

        MaskReg cmpResult;
        MaskReg zeroMask;
        MaskReg preMaskScale;
        MaskReg invalidDataMask;
        MaskReg specialDataMask;

        for (uint16_t i = 0; i < LoopNum1VF; i++) {
            preMaskScale = Reg::UpdateMask<uint16_t>(totalScaleInUB);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vfLen16);
            Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            Reg::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::StoreDist::DIST_PACK_B16>(
                scaleLocalAddr, scaleValue, vfLen32, preMaskScale);

            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                recipScaleLocalAddr, halfScale, vfLen16, preMaskScale);
        }
    }
}

// ========================================================================
// ComputeData (exact copy from ops-nn, FP8 output with interleaved cast)
// ========================================================================
__aicore__ inline void DynamicMxQuantOp::ComputeData(
    __ubuf__ bfloat16_t *xLocalAddr,
    __ubuf__ uint16_t *recipScaleLocalAddr,
    __ubuf__ int8_t *yLocalAddr,
    uint16_t LoopNum2VF)
{
    constexpr uint16_t vfLen16Double = AscendC::VECTOR_REG_WIDTH / sizeof(uint16_t) * 2;
    constexpr uint16_t elementAfterReduce = AscendC::VECTOR_REG_WIDTH / 32;

    __VEC_SCOPE__
    {
        MaskReg dataMask1 = Reg::CreateMask<bfloat16_t>();
        MaskReg dataMask2 = Reg::CreateMask<bfloat16_t>();
        MaskReg dataMask3 = Reg::CreateMask<bfloat16_t>();
        MaskReg dataMask4 = Reg::CreateMask<bfloat16_t>();
        MaskReg dataMask5 = Reg::CreateMask<fp8_e4m3fn_t>();
        MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

        RegTensor<uint16_t> halfScaleForMul;
        RegTensor<float> floatScaleForMul;
        RegTensor<bfloat16_t> vdExp0;
        RegTensor<bfloat16_t> vdExp1;
        RegTensor<float> vdExp0FP32Zero;
        RegTensor<float> vdExp0FP32One;
        RegTensor<float> vdExp1FP32Zero;
        RegTensor<float> vdExp1FP32One;
        RegTensor<fp8_e4m3fn_t> vdExp0FP8Zero;
        RegTensor<fp8_e4m3fn_t> vdExp0FP8One;
        RegTensor<fp8_e4m3fn_t> vdExp1FP8Zero;
        RegTensor<fp8_e4m3fn_t> vdExp1FP8One;

        static constexpr Reg::CastTrait castTrait32to80 = {
            Reg::RegLayout::ZERO, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTrait32to81 = {
            Reg::RegLayout::ONE, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTrait32to82 = {
            Reg::RegLayout::TWO, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTrait32to83 = {
            Reg::RegLayout::THREE, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTraitZero = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTraitOne = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        for (uint16_t i = 0; i < LoopNum2VF; i++) {
            Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, xLocalAddr, vfLen16Double);
            Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, recipScaleLocalAddr, elementAfterReduce);

            // BF16 path: multiply in BF16, cast to FP32, then to FP8
            Reg::Mul(vdExp0, vdExp0, (RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            Reg::Mul(vdExp1, vdExp1, (RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);

            Reg::Cast<float, bfloat16_t, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
            Reg::Cast<float, bfloat16_t, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
            Reg::Cast<float, bfloat16_t, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
            Reg::Cast<float, bfloat16_t, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);

            Reg::Cast<fp8_e4m3fn_t, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
            Reg::Cast<fp8_e4m3fn_t, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
            Reg::Cast<fp8_e4m3fn_t, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
            Reg::Cast<fp8_e4m3fn_t, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

            Reg::Add((RegTensor<uint8_t>&)vdExp0FP8Zero, (RegTensor<uint8_t>&)vdExp0FP8Zero,
                (RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
            Reg::Add((RegTensor<uint8_t>&)vdExp1FP8Zero, (RegTensor<uint8_t>&)vdExp1FP8Zero,
                (RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);
            Reg::Add((RegTensor<uint8_t>&)vdExp0FP8Zero, (RegTensor<uint8_t>&)vdExp0FP8Zero,
                (RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);

            Reg::StoreAlign<int8_t, Reg::PostLiteral::POST_MODE_UPDATE,
                Reg::StoreDist::DIST_NORM_B8>(
                yLocalAddr, (RegTensor<int8_t>&)vdExp0FP8Zero, vfLen16Double, dataMask5);
        }
    }
}

// ========================================================================
// Entry points (matching megakernel convention)
// ========================================================================
extern "C" __attribute__((noinline)) __aicore__ void tiled_dynamic_mx_quant_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *io = (__gm__ uint64_t *)((__gm__ char *)ios);
    __gm__ bfloat16_t *xGm = (__gm__ bfloat16_t *)(io[0]);
    __gm__ uint8_t    *yGm = (__gm__ uint8_t *)(io[1]);
    __gm__ uint8_t    *sGm = (__gm__ uint8_t *)(io[2]);

    __gm__ TileOps::DynamicMxQuantTilingData *tp =
        (__gm__ TileOps::DynamicMxQuantTilingData *)args;
    TileOps::DynamicMxQuantTilingData td;
    td.tilingKey         = tp->tilingKey;
    td.ubSize            = tp->ubSize;
    td.roundMode         = tp->roundMode;
    td.blockSize         = tp->blockSize;
    td.totalCoreNum      = tp->totalCoreNum;
    td.usedCoreNum       = tp->usedCoreNum;
    td.rowTileNum        = tp->rowTileNum;
    td.colTileNum        = tp->colTileNum;
    td.rowNum            = tp->rowNum;
    td.colNum            = tp->colNum;
    td.colNormalBlockNum = tp->colNormalBlockNum;
    td.colTailLen        = tp->colTailLen;
    td.rowNormalBlockNum = tp->rowNormalBlockNum;
    td.rowTailLen        = tp->rowTailLen;
    td.maxUbBlockNum     = tp->maxUbBlockNum;
    td.dstTypeMax        = tp->dstTypeMax;
    td.invDstTypeMax     = tp->invDstTypeMax;

    DynamicMxQuantOp op;
    op.Init(xGm, yGm, sGm, &td, tId);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
}

extern "C" __attribute__((noinline, used)) __aicore__ void tiled_dynamic_mx_quant_mk_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    uint32_t totalTiles = static_cast<uint32_t>(args_ptr[0]);
    uint32_t perCore = (totalTiles + tCnt - 1) / tCnt;
    uint32_t start = tId * perCore;
    uint32_t end = start + perCore;
    if (end > totalTiles) end = totalTiles;
    bool first = true;
    for (uint32_t tid = start; tid < end; ++tid) {
        if (first) {
            {
                const pk_runtime::OperatorCall invocation(args, static_cast<uint16_t>(tid), static_cast<uint16_t>(totalTiles), pk_runtime::OperatorDependencies(sysArgs));
                tiled_dynamic_mx_quant_impl_v2((__gm__ const uint64_t *)ios, &invocation.system);
            }
            first = false;
        } else {
            {
                const pk_runtime::OperatorCall invocation(args, static_cast<uint16_t>(tid), static_cast<uint16_t>(totalTiles));
                tiled_dynamic_mx_quant_impl_v2((__gm__ const uint64_t *)ios, &invocation.system);
            }
        }
    }
}

extern "C" __attribute__((used)) __global__ __aicore__ void tiled_dynamic_mx_quant_mk() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_dynamic_mx_quant_mk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
