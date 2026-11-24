/**
 * dynamic_quant_v2 kernel - Per-token dynamic quantization: BF16 to FP8_E4M3FN
 * Optimized with double buffering.
 */

#include "pk_kernel_args.h"
#include "kernel_operator.h"
#include "../dynamic_quant_v2_tiling_data.h"

using namespace AscendC;

constexpr float FP8_E4M3FN_MAX = 448.0f;
constexpr float FP8_MAX_INV = 1.0f / FP8_E4M3FN_MAX;
constexpr float FP8_OFFSET_INV = 1.0f / (FP8_E4M3FN_MAX * 2.0f);

constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t ALIGN_ELEM = ALIGN_BYTES / sizeof(uint16_t);
constexpr uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);

constexpr uint32_t DOUBLE_BUFFER = 1;

__aicore__ static inline uint32_t AlignedD(uint32_t D) {
    return (D + ALIGN_ELEM - 1) / ALIGN_ELEM * ALIGN_ELEM;
}

static constexpr MicroAPI::CastTrait CAST_BF16_F32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

static constexpr MicroAPI::CastTrait CAST_F32_FP8 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

static constexpr MicroAPI::DivSpecificMode __divMode = {
    MicroAPI::MaskMergeMode::ZEROING, true};

class DynamicQuantV2Op {
public:
    __aicore__ inline void Init(
        TPipe &pipe,
        __gm__ bfloat16_t *x, __gm__ fp8_e4m3fn_t *y,
        __gm__ float *s, __gm__ float *o,
        const TileOps::DynamicQuantV2TilingData &td, uint16_t tId);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t multiRow, int32_t loopNum);
    __aicore__ inline void Compute(int32_t multiRow);
    __aicore__ inline void CopyOut(int32_t multiRow, int32_t loopCount);

    __aicore__ inline void ComputeSymVF(__local_mem__ bfloat16_t *xAddr,
        __local_mem__ fp8_e4m3fn_t *yAddr, __local_mem__ float *scaleAddr, int32_t multiRow);
    __aicore__ inline void ComputeAsymVF(__local_mem__ bfloat16_t *xAddr,
        __local_mem__ fp8_e4m3fn_t *yAddr, __local_mem__ float *scaleAddr,
        __local_mem__ float *offsetAddr, int32_t multiRow);

    __aicore__ inline void DataCopyInputVF(__local_mem__ bfloat16_t *xAddr,
        MicroAPI::RegTensor<float> &vregRes, MicroAPI::MaskReg pregMask);

    __aicore__ inline void ComputeScaleSymVF(__local_mem__ bfloat16_t *xAddr,
        __local_mem__ float *scaleAddr,
        MicroAPI::RegTensor<float> &vregDupScale, int32_t indexRow);

    __aicore__ inline void ComputeScaleAsymVF(__local_mem__ bfloat16_t *xAddr,
        __local_mem__ float *scaleAddr, __local_mem__ float *offsetAddr,
        MicroAPI::RegTensor<float> &vregDupScale,
        MicroAPI::RegTensor<float> &vregDupOffset, int32_t indexRow);

    __aicore__ inline void ComputeYVF(__local_mem__ bfloat16_t *xAddr,
        __local_mem__ fp8_e4m3fn_t *yAddr,
        MicroAPI::RegTensor<float> &vregDupScale,
        MicroAPI::RegTensor<float> &vregDupOffset, int32_t indexRow, bool isSym);

    uint32_t coreNum_, rowLen_, alignedD_;
    uint32_t headCoreNum_, rowPerHead_, rowPerTail_;
    uint32_t multiRowHead_, multiRowTail_, totalRows_;
    uint32_t isSymmetrical_;

    int32_t myRows_, multiRowNum_, loopCnt_, remainRow_;
    uint16_t tId_;
    int32_t blockIdx_;

    GlobalTensor<bfloat16_t> inGm_;
    GlobalTensor<fp8_e4m3fn_t> outGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;

    TPipe *pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> scaleQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> offsetQueue_;

    uint32_t sizeHalfLen_;
    uint32_t outAlignLen_;
    uint32_t tailNum_;
    uint32_t lenGMMultiRow_;
    uint32_t lenMultiRow_;
    uint32_t sizeFloatLen_;
    uint32_t rightPadding_;
};

__aicore__ inline void DynamicQuantV2Op::Init(
    TPipe &pipe,
    __gm__ bfloat16_t *x, __gm__ fp8_e4m3fn_t *y,
    __gm__ float *s, __gm__ float *o,
    const TileOps::DynamicQuantV2TilingData &td, uint16_t tId) {
    pipe_ = &pipe;
    AscendC::SetCtrlSpr<60, 60>(0);

    coreNum_ = td.coreNum;
    rowLen_ = td.rowLen;
    headCoreNum_ = td.headCoreNum;
    rowPerHead_ = td.rowPerHeadCore;
    rowPerTail_ = td.rowPerTailCore;
    multiRowHead_ = td.multiRowNumHeadCore;
    multiRowTail_ = td.multiRowNumTailCore;
    totalRows_ = td.totalRows;
    isSymmetrical_ = td.isSymmetrical;

    alignedD_ = AlignedD(rowLen_);
    blockIdx_ = tId;
    tId_ = tId;

    if (blockIdx_ < static_cast<int32_t>(headCoreNum_)) {
        multiRowNum_ = multiRowHead_;
        loopCnt_ = rowPerHead_ / multiRowNum_;
        remainRow_ = rowPerHead_ % multiRowNum_;
        myRows_ = rowPerHead_;
    } else {
        multiRowNum_ = multiRowTail_;
        loopCnt_ = rowPerTail_ / multiRowNum_;
        remainRow_ = rowPerTail_ % multiRowNum_;
        myRows_ = rowPerTail_;
    }
    if (myRows_ == 0)
        return;

    sizeHalfLen_ = (rowLen_ + 15) / 16 * 16;
    rightPadding_ = sizeHalfLen_ - rowLen_;
    outAlignLen_ = rowLen_;
    tailNum_ = rowLen_ % VL;
    if (tailNum_ == 0)
        tailNum_ = VL;
    lenGMMultiRow_ = multiRowNum_ * rowLen_;
    lenMultiRow_ = multiRowNum_ * sizeHalfLen_;
    sizeFloatLen_ = (multiRowNum_ + 7) / 8 * 8;

    // 移除 mask 成员变量创建

    uint32_t lenHead = rowPerHead_ * rowLen_;
    uint32_t lenTail = rowPerTail_ * rowLen_;

    if (blockIdx_ < static_cast<int32_t>(headCoreNum_)) {
        inGm_.SetGlobalBuffer((__gm__ bfloat16_t *)x + blockIdx_ * lenHead, lenHead);
        outGm_.SetGlobalBuffer((__gm__ fp8_e4m3fn_t *)y + blockIdx_ * lenHead, lenHead);
        scaleGm_.SetGlobalBuffer((__gm__ float *)s + blockIdx_ * rowPerHead_, rowPerHead_);
        if (!isSymmetrical_) {
            offsetGm_.SetGlobalBuffer((__gm__ float *)o + blockIdx_ * rowPerHead_, rowPerHead_);
        }
    } else {
        uint32_t tailIdx = blockIdx_ - headCoreNum_;
        inGm_.SetGlobalBuffer((__gm__ bfloat16_t *)x + headCoreNum_ * lenHead + tailIdx * lenTail, lenTail);
        outGm_.SetGlobalBuffer((__gm__ fp8_e4m3fn_t *)y + headCoreNum_ * lenHead + tailIdx * lenTail, lenTail);
        uint32_t baseRow = headCoreNum_ * rowPerHead_ + tailIdx * rowPerTail_;
        scaleGm_.SetGlobalBuffer((__gm__ float *)s + baseRow, rowPerTail_);
        if (!isSymmetrical_) {
            offsetGm_.SetGlobalBuffer((__gm__ float *)o + baseRow, rowPerTail_);
        }
    }

    pipe_->InitBuffer(inQueue_, DOUBLE_BUFFER, lenMultiRow_ * sizeof(uint16_t));
    pipe_->InitBuffer(outQueue_, DOUBLE_BUFFER, multiRowNum_ * rowLen_ * sizeof(fp8_e4m3fn_t));
    pipe_->InitBuffer(scaleQueue_, DOUBLE_BUFFER, sizeFloatLen_ * sizeof(float));
    if (!isSymmetrical_) {
        pipe_->InitBuffer(offsetQueue_, DOUBLE_BUFFER, sizeFloatLen_ * sizeof(float));
    }
}

__aicore__ inline void DynamicQuantV2Op::Process() {
    if (blockIdx_ >= static_cast<int32_t>(coreNum_))
        return;

    for (int32_t i = 0; i < loopCnt_; i++) {
        CopyIn(multiRowNum_, i);
        Compute(multiRowNum_);
        CopyOut(multiRowNum_, i);
    }

    if (remainRow_ > 0) {
        CopyIn(remainRow_, loopCnt_);
        Compute(remainRow_);
        CopyOut(remainRow_, loopCnt_);
    }
}

__aicore__ inline void DynamicQuantV2Op::CopyIn(int32_t multiRow, int32_t loopNum) {
    LocalTensor<bfloat16_t> inLocal = inQueue_.AllocTensor<bfloat16_t>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(multiRow),
        static_cast<uint32_t>(rowLen_ * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> padParams{true, 0, static_cast<uint8_t>(rightPadding_), 0};
    DataCopyPad(inLocal, inGm_[loopNum * lenGMMultiRow_], copyParams, padParams);
    inQueue_.EnQue(inLocal);
}

__aicore__ inline void DynamicQuantV2Op::Compute(int32_t multiRow) {
    LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
    LocalTensor<fp8_e4m3fn_t> outLocal = outQueue_.AllocTensor<fp8_e4m3fn_t>();
    LocalTensor<bfloat16_t> xLocal = inQueue_.DeQue<bfloat16_t>();

    __local_mem__ bfloat16_t *xAddr = (__local_mem__ bfloat16_t *)xLocal.GetPhyAddr();
    __local_mem__ fp8_e4m3fn_t *yAddr = (__local_mem__ fp8_e4m3fn_t *)outLocal.GetPhyAddr();
    __local_mem__ float *scaleAddr = (__local_mem__ float *)scaleLocal.GetPhyAddr();

    if (isSymmetrical_) {
        ComputeSymVF(xAddr, yAddr, scaleAddr, multiRow);
        outQueue_.EnQue(outLocal);
        scaleQueue_.EnQue(scaleLocal);
        inQueue_.FreeTensor(xLocal);
    } else {
        LocalTensor<float> offsetLocal = offsetQueue_.AllocTensor<float>();
        __local_mem__ float *offsetAddr = (__local_mem__ float *)offsetLocal.GetPhyAddr();
        ComputeAsymVF(xAddr, yAddr, scaleAddr, offsetAddr, multiRow);
        outQueue_.EnQue(outLocal);
        scaleQueue_.EnQue(scaleLocal);
        offsetQueue_.EnQue(offsetLocal);
        inQueue_.FreeTensor(xLocal);
    }
}

__aicore__ inline void DynamicQuantV2Op::CopyOut(int32_t multiRow, int32_t loopCount) {
    LocalTensor<fp8_e4m3fn_t> yLocal = outQueue_.DeQue<fp8_e4m3fn_t>();
    LocalTensor<float> scaleLocal = scaleQueue_.DeQue<float>();

    if (!isSymmetrical_) {
        LocalTensor<float> offsetLocal = offsetQueue_.DeQue<float>();
        DataCopyExtParams offsetCp{1, static_cast<uint32_t>(multiRow * sizeof(float)), 0, 0, 0};
        DataCopyPad(offsetGm_[loopCount * multiRowNum_], offsetLocal, offsetCp);
        offsetQueue_.FreeTensor(offsetLocal);
    }

    DataCopyExtParams yCp{static_cast<uint16_t>(multiRow),
        static_cast<uint32_t>(rowLen_ * sizeof(fp8_e4m3fn_t)), 0, 0, 0};
    DataCopyPad(outGm_[loopCount * lenGMMultiRow_], yLocal, yCp);

    DataCopyExtParams scaleCp{1, static_cast<uint32_t>(multiRow * sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleGm_[loopCount * multiRowNum_], scaleLocal, scaleCp);

    outQueue_.FreeTensor(yLocal);
    scaleQueue_.FreeTensor(scaleLocal);
}

__aicore__ inline void DynamicQuantV2Op::DataCopyInputVF(
    __local_mem__ bfloat16_t *xAddr,
    MicroAPI::RegTensor<float> &vregRes, MicroAPI::MaskReg pregMask) {
    MicroAPI::RegTensor<bfloat16_t> vregX;
    MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregX, xAddr);
    MicroAPI::Cast<float, bfloat16_t, CAST_BF16_F32>(vregRes, vregX, pregMask);
}

__aicore__ inline void DynamicQuantV2Op::ComputeScaleSymVF(
    __local_mem__ bfloat16_t *xAddr, __local_mem__ float *scaleAddr,
    MicroAPI::RegTensor<float> &vregDupScale, int32_t indexRow) {
    MicroAPI::RegTensor<float> vregInput;
    MicroAPI::RegTensor<float> vregAbs;
    MicroAPI::RegTensor<float> vregMaxX;
    MicroAPI::RegTensor<float> vregReduceMaxX;
    MicroAPI::RegTensor<float> vregScale;

    MicroAPI::MaskReg preg1 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg preg5 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    MicroAPI::UnalignReg ureg0;

    uint32_t rowCount = sizeHalfLen_;
    uint16_t vfLoop = (rowCount + VL - 1) / VL;

    MicroAPI::Duplicate(vregMaxX, -__builtin_inff(), preg1);

    for (uint16_t j = 0; j < vfLoop; j++) {
        DataCopyInputVF(xAddr + indexRow * rowCount + j * VL, vregInput, preg1);
        MicroAPI::Abs(vregAbs, vregInput, preg1);
        MicroAPI::Max(vregMaxX, vregAbs, vregMaxX, preg1);
    }

    MicroAPI::ReduceMax(vregReduceMaxX, vregMaxX, preg1);
    MicroAPI::Muls(vregScale, vregReduceMaxX, FP8_MAX_INV, preg5);
    MicroAPI::Duplicate(vregDupScale, vregScale, preg1);
    MicroAPI::DataCopyUnAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        scaleAddr, vregScale, ureg0, 1);
    MicroAPI::DataCopyUnAlignPost(scaleAddr, ureg0, 0);
}

__aicore__ inline void DynamicQuantV2Op::ComputeScaleAsymVF(
    __local_mem__ bfloat16_t *xAddr, __local_mem__ float *scaleAddr,
    __local_mem__ float *offsetAddr,
    MicroAPI::RegTensor<float> &vregDupScale,
    MicroAPI::RegTensor<float> &vregDupOffset, int32_t indexRow) {
    MicroAPI::RegTensor<float> vregInput;
    MicroAPI::RegTensor<float> vregMaxX;
    MicroAPI::RegTensor<float> vregMinX;
    MicroAPI::RegTensor<float> vregReduceMaxX;
    MicroAPI::RegTensor<float> vregReduceMinX;
    MicroAPI::RegTensor<float> vregReduceMaxXTail;
    MicroAPI::RegTensor<float> vregReduceMinXTail;
    MicroAPI::RegTensor<float> vregFinalMax;
    MicroAPI::RegTensor<float> vregFinalMin;
    MicroAPI::RegTensor<float> vregMaxSubMin;
    MicroAPI::RegTensor<float> vregScale;
    MicroAPI::RegTensor<float> vregMaxDivScale;
    MicroAPI::RegTensor<float> vregNegMaxDivScale;
    MicroAPI::RegTensor<float> vregOffset;

    MicroAPI::MaskReg preg1 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg preg5 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    MicroAPI::UnalignReg ureg0;
    MicroAPI::UnalignReg ureg1;

    uint32_t rowCount = sizeHalfLen_;
    uint16_t vfLoop = (rowCount + VL - 1) / VL;
    uint32_t sregTail = tailNum_;

    MicroAPI::Duplicate(vregMaxX, -__builtin_inff(), preg1);
    MicroAPI::Duplicate(vregMinX, __builtin_inff(), preg1);

    for (uint16_t j = 0; j < vfLoop - 1; j++) {
        DataCopyInputVF(xAddr + indexRow * rowCount + j * VL, vregInput, preg1);
        MicroAPI::Max(vregMaxX, vregInput, vregMaxX, preg1);
        MicroAPI::Min(vregMinX, vregInput, vregMinX, preg1);
    }

    MicroAPI::ReduceMax(vregReduceMaxX, vregMaxX, preg1);
    MicroAPI::ReduceMin(vregReduceMinX, vregMinX, preg1);

    MicroAPI::MaskReg preg4 = MicroAPI::UpdateMask<float>(sregTail);
    DataCopyInputVF(xAddr + indexRow * rowCount + (vfLoop - 1) * VL, vregInput, preg4);
    MicroAPI::ReduceMax(vregReduceMaxXTail, vregInput, preg4);
    MicroAPI::ReduceMin(vregReduceMinXTail, vregInput, preg4);

    MicroAPI::Max(vregFinalMax, vregReduceMaxX, vregReduceMaxXTail, preg5);
    MicroAPI::Min(vregFinalMin, vregReduceMinX, vregReduceMinXTail, preg5);

    MicroAPI::Sub(vregMaxSubMin, vregFinalMax, vregFinalMin, preg5);
    MicroAPI::Muls(vregScale, vregMaxSubMin, FP8_OFFSET_INV, preg5);
    MicroAPI::Duplicate(vregDupScale, vregScale, preg1);

    MicroAPI::Div<float, &__divMode>(vregMaxDivScale, vregFinalMax, vregScale, preg5);
    MicroAPI::Muls(vregNegMaxDivScale, vregMaxDivScale, -1.0f, preg5);
    MicroAPI::Adds(vregOffset, vregNegMaxDivScale, FP8_E4M3FN_MAX, preg5);
    MicroAPI::Duplicate(vregDupOffset, vregOffset, preg1);

    MicroAPI::DataCopyUnAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        scaleAddr, vregScale, ureg0, 1);
    MicroAPI::DataCopyUnAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        offsetAddr, vregOffset, ureg1, 1);
    MicroAPI::DataCopyUnAlignPost(scaleAddr, ureg0, 0);
    MicroAPI::DataCopyUnAlignPost(offsetAddr, ureg1, 0);
}

__aicore__ inline void DynamicQuantV2Op::ComputeYVF(
    __local_mem__ bfloat16_t *xAddr, __local_mem__ fp8_e4m3fn_t *yAddr,
    MicroAPI::RegTensor<float> &vregDupScale,
    MicroAPI::RegTensor<float> &vregDupOffset, int32_t indexRow, bool isSym) {
    MicroAPI::RegTensor<float> vregInput;
    MicroAPI::RegTensor<float> vregXDivScale;
    MicroAPI::RegTensor<float> vregYFp32;
    MicroAPI::RegTensor<fp8_e4m3fn_t> vregY;

    uint16_t vfLoop = (sizeHalfLen_ + VL - 1) / VL;
    MicroAPI::MaskReg preg2 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

    for (uint16_t j = 0; j < vfLoop; j++) {
        auto storeAddr = yAddr + indexRow * outAlignLen_ + j * VL;

        DataCopyInputVF(xAddr + indexRow * sizeHalfLen_ + j * VL, vregInput, preg2);

        if (isSym) {
            MicroAPI::Div<float, &__divMode>(vregYFp32, vregInput, vregDupScale, preg2);
        } else {
            MicroAPI::Div<float, &__divMode>(vregXDivScale, vregInput, vregDupScale, preg2);
            MicroAPI::Add(vregYFp32, vregXDivScale, vregDupOffset, preg2);
        }

        MicroAPI::Cast<fp8_e4m3fn_t, float, CAST_F32_FP8>(vregY, vregYFp32, preg2);
        MicroAPI::DataCopy<fp8_e4m3fn_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
            storeAddr, vregY, preg2);
    }
}

__aicore__ inline void DynamicQuantV2Op::ComputeSymVF(
    __local_mem__ bfloat16_t *xAddr, __local_mem__ fp8_e4m3fn_t *yAddr,
    __local_mem__ float *scaleAddr, int32_t multiRow) {
    __VEC_SCOPE__ {
        for (uint16_t indexRow = 0; indexRow < static_cast<uint16_t>(multiRow); indexRow++) {
            MicroAPI::RegTensor<float> vregDupScale;
            MicroAPI::RegTensor<float> vregDupOffset;
            ComputeScaleSymVF(xAddr, scaleAddr + indexRow, vregDupScale, indexRow);
            ComputeYVF(xAddr, yAddr, vregDupScale, vregDupOffset, indexRow, true);
        }
    }
}

__aicore__ inline void DynamicQuantV2Op::ComputeAsymVF(
    __local_mem__ bfloat16_t *xAddr, __local_mem__ fp8_e4m3fn_t *yAddr,
    __local_mem__ float *scaleAddr, __local_mem__ float *offsetAddr, int32_t multiRow) {
    __VEC_SCOPE__ {
        for (uint16_t indexRow = 0; indexRow < static_cast<uint16_t>(multiRow); indexRow++) {
            MicroAPI::RegTensor<float> vregDupScale;
            MicroAPI::RegTensor<float> vregDupOffset;
            ComputeScaleAsymVF(xAddr, scaleAddr + indexRow, offsetAddr + indexRow,
                vregDupScale, vregDupOffset, indexRow);
            ComputeYVF(xAddr, yAddr, vregDupScale, vregDupOffset, indexRow, false);
        }
    }
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_dynamic_quant_v2_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *io = (__gm__ uint64_t *)((__gm__ char *)ios);
    __gm__ bfloat16_t *xGm = (__gm__ bfloat16_t *)(io[0]);
    __gm__ fp8_e4m3fn_t *yGm = (__gm__ fp8_e4m3fn_t *)(io[1]);
    __gm__ float *sGm = (__gm__ float *)(io[2]);
    __gm__ float *oGm = (__gm__ float *)(io[3]);

    __gm__ TileOps::DynamicQuantV2TilingData *tp =
        (__gm__ TileOps::DynamicQuantV2TilingData *)args;
    TileOps::DynamicQuantV2TilingData td;
    td.coreNum = tp->coreNum;
    td.rowLen = tp->rowLen;
    td.headCoreNum = tp->headCoreNum;
    td.rowPerHeadCore = tp->rowPerHeadCore;
    td.rowPerTailCore = tp->rowPerTailCore;
    td.multiRowNumHeadCore = tp->multiRowNumHeadCore;
    td.multiRowNumTailCore = tp->multiRowNumTailCore;
    td.totalRows = tp->totalRows;
    td.ubSize = tp->ubSize;
    td.isSymmetrical = tp->isSymmetrical;
    td.dtypeMax = tp->dtypeMax;
    td.dtypeMin = tp->dtypeMin;

    if (tId >= td.coreNum)
        return;

    TPipe pipe;
    DynamicQuantV2Op op;
    op.Init(pipe, xGm, yGm, sGm, oGm, td, tId);
    pk_runtime::OperatorWait(sysArgs);
    op.Process();
}

extern "C" __attribute__((noinline, used)) __aicore__ void tiled_dynamic_quant_v2_mk_impl_v2(__gm__ const uint64_t *packedArgs,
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
    if (end > totalTiles)
        end = totalTiles;
    bool first = true;
    for (uint32_t tid = start; tid < end; ++tid) {
        if (first) {
            {
                const pk_runtime::OperatorCall invocation(args, static_cast<uint16_t>(tid), static_cast<uint16_t>(totalTiles), pk_runtime::OperatorDependencies(sysArgs));
                tiled_dynamic_quant_v2_impl_v2((__gm__ const uint64_t *)ios, &invocation.system);
            }
            first = false;
        } else {
            {
                const pk_runtime::OperatorCall invocation(args, static_cast<uint16_t>(tid), static_cast<uint16_t>(totalTiles));
                tiled_dynamic_quant_v2_impl_v2((__gm__ const uint64_t *)ios, &invocation.system);
            }
        }
    }
}

extern "C" __attribute__((used)) __global__ __aicore__ void tiled_dynamic_quant_v2_mk() {
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    tiled_dynamic_quant_v2_mk_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}
