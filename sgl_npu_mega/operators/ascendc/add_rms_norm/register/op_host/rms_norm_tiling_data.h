#ifndef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#define ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H

#include <cstdint>
#include <climits>
#include <cstdio>
// #include <mki/utils/assert/assert.h>
// #include <mki/utils/log/log.h>
// #include <mki/utils/platform/platform_info.h>
// #include <mki/launch_param.h>
// #include <mki/kernel_info.h>
#include "rms_norm_tiling_data.h"
#include <vector>

#define UB_SIZE (192 * 1024)

struct RmsNormForwardTilingData {
    void* InputX;
    void* InputGamma;
    void* OutputY;
    void* OutputRstd;
    uint32_t numRow;
    uint32_t numCol;  // output stride
    uint32_t stride;  // input stride
    uint32_t batchSize;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t tilingkey;
    uint32_t offset;  // the input offset to distinguish Q and K
    uint32_t tileSize;
};

using Status = uint32_t;

struct TilingTensor {
    uint64_t DimCnt;
    std::vector<uint32_t> info;
    uint32_t* GetShape()
    {
        return info.data();
    }
    uint64_t size()
    {
        return DimCnt;
    }
    uint64_t GetNumel()
    {
        uint64_t res = 1;
        for (int i = 0; i < DimCnt; ++i) {
            res *= info[i];
            if (res > UINT_MAX)
                return -1;
        }
        return res;
    }
    TilingTensor(){};
    TilingTensor(uint64_t DimCnt_, std::vector<uint32_t> info_) : DimCnt(DimCnt_), info(info_)
    {
    }
};

#define DTYPE_KEY_FP16 1
#define DTYPE_KEY_FP32 2
#define DTYPE_KEY_BF16 3
#define DTYPE_KEY_WEIGHT 10
#define UB_FACTOR_B16 12288
#define UB_FACTOR_B32 10240
#define GAMMA_INDEX 1
#define WRONG_STATUS 1
#define OK_STATUS 0
#define TENSOR_DTYPE_FLOAT 1
#define TENSOR_DTYPE_BF16 2

template <typename T>
inline T CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

inline Status RmsNormTiling(void* InputX, void* InputGamma, void* OutputY, void* OutputRstd, TilingTensor xTensor,
                            TilingTensor gammaTensor, const float epsilon, RmsNormForwardTilingData* tiling_, int dtype,
                            uint32_t strideIn /* QKV stride */, uint32_t offset, uint32_t tileSize /* tileSize */,
                            uint32_t blockFactor = 1)
{
    if (InputX == nullptr || InputGamma == nullptr || OutputY == nullptr || OutputRstd == nullptr) {
        return puts("intput or output is nullptr"), WRONG_STATUS;
    }
    if (tiling_ == nullptr) {
        return puts("tiling ptr is null"), WRONG_STATUS;
    }
    auto xShape = xTensor.GetShape();
    auto gammaShape = gammaTensor.GetShape();
    uint32_t ubFactor = UB_FACTOR_B16;
    auto numCol = static_cast<uint32_t>(gammaTensor.GetNumel());
    float avgFactor = (numCol == 0) ? 0 : 1.0 / numCol;
    size_t xDimNum = xTensor.size();
    size_t gammaDimNum = gammaTensor.size();
    int64_t numRowTmp = 1;
    int32_t startDim = xDimNum - gammaDimNum;
    if (startDim < 0) {
        return puts("x's dim should greater than gamma's dim!"), WRONG_STATUS;
    }
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        if (xShape[i] > 0 && numRowTmp <= UINT_MAX / xShape[i]) {
            numRowTmp *= xShape[i];
        } else {
            return puts("numRowTmp is invalid!"), WRONG_STATUS;
        }
    }
    uint32_t numRow = static_cast<uint32_t>(numRowTmp);
    uint32_t rowFactor = 1;
    auto dataType = dtype;
    uint32_t dtypeKey = DTYPE_KEY_FP16;
    if (dataType == TENSOR_DTYPE_FLOAT) {
        dtypeKey = DTYPE_KEY_FP32;
        ubFactor = UB_FACTOR_B32;
    }
    if (dataType == TENSOR_DTYPE_BF16) {
        dtypeKey = DTYPE_KEY_BF16;
    }
    uint32_t splitD = numCol > ubFactor ? 1 : 0;

    uint32_t tilingKey = dtypeKey * DTYPE_KEY_WEIGHT + splitD;
    tiling_->numRow = numRow;
    tiling_->batchSize = int(xShape[0]);
    tiling_->numCol = numCol;
    tiling_->stride = strideIn;
    tiling_->offset = offset;
    tiling_->blockFactor = blockFactor;
    tiling_->rowFactor = rowFactor;
    tiling_->ubFactor = ubFactor;
    tiling_->epsilon = epsilon;
    tiling_->avgFactor = avgFactor;
    tiling_->tilingkey = tilingKey;
    tiling_->tileSize = tileSize;
    tiling_->InputX = InputX;
    tiling_->InputGamma = InputGamma;
    tiling_->OutputY = OutputY;
    tiling_->OutputRstd = OutputRstd;
    return OK_STATUS;

}  // namespace AsdOps

#endif