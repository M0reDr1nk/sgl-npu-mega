/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_v4_tiling.h
 * \brief Host tiling helper and AICore-safe tiling data struct for layer_norm_v4 (Common path).
 *
 * This implementation is based on ops-nn LayerNormV4CommonTiling:
 *   - 700/701/702 tiling keys for fp32/fp32, fp16/fp16, bf16/bf16.
 *   - One AIV core processes a contiguous block of rows; the row block is
 *     processed in UB-friendly column tiles.
 *
 * Adaptations for the mk-codehub/Blade framework are documented in the
 * implementation comments.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_LAYER_NORM_V4_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_LAYER_NORM_V4_H_

#include <cstdint>
#include <climits>
#include <cstdio>

// Internal dtype codes. Same mapping as ops-nn GetKeyForDType.
#define TENSOR_DTYPE_FP16 0
#define TENSOR_DTYPE_FLOAT 1
#define TENSOR_DTYPE_BF16 2

// Common tiling key base, matching ops-nn LayerNormV4TilingKey.
#define LAYER_NORM_V4_COMMON_KEY_BASE 700

#define LAYER_NORM_V4_COMMON_KEY_MIXED_BF16 710 //支持混合精度

// Conservative hardware constants. Blade does not expose platform info at
// tiling time, so we hard-code the values used by ops-nn on dav-c220.
#define AICORE_NUM 16
#define UB_SIZE_TOTAL (192 * 1024)
#define SIZE_OF_FLOAT 4
#define BLOCK_SIZE 32
#define OTHERS_UB_SIZE (3 * 1024)
#define FLOAT_BLOCK_ALIGN_NUM 8
#define HALF_BLOCK_ALIGN_NUM 16

#define WRONG_STATUS 1
#define OK_STATUS 0

using Status = uint32_t;

#pragma pack(1)
struct LayerNormV4CommonTilingData {
    // Field order mirrors ops-nn LayerNormV4CommonTilingData.
    int64_t numBlocks = 0;
    uint32_t colSize = 0;   // normalized dimension (row length), ops-nn calls this rowSize
    uint32_t rowSize = 0;   // number of rows to normalize, ops-nn calls this colSize
    float eps = 0.0f;
    uint32_t space = 0;
    float coefficient = 0.0f; // 1 / colSize
    uint32_t nullptrGamma = 0;
    uint32_t nullptrBeta = 0;

    // Extra field required by Blade dispatch because Blade kernels do not use
    // the CANN TILING_KEY_IS mechanism.
    uint32_t tilingKey = 0;
};
#pragma pack()

#ifndef __CCE_AICORE__

#include <vector>
#include <algorithm>

struct TilingTensor {
    uint64_t DimCnt;
    std::vector<uint32_t> info;
    uint32_t* GetShape() { return info.data(); }
    uint64_t size() { return DimCnt; }
    uint64_t GetNumel() {
        uint64_t res = 1;
        for (int i = 0; i < static_cast<int>(DimCnt); ++i) {
            res *= info[i];
            if (res > UINT_MAX) {
                return static_cast<uint64_t>(-1);
            }
        }
        return res;
    }
    TilingTensor() {}
    TilingTensor(uint64_t DimCnt_, std::vector<uint32_t> info_) : DimCnt(DimCnt_), info(info_) {}
};

template <typename T>
inline T CeilDiv(T x, T y) {
    return y == 0 ? x : (x + y - 1) / y;
}

inline uint32_t GetDTypeKey(uint32_t dtype) {
    switch (dtype) {
        case TENSOR_DTYPE_FLOAT:
            return 0;
        case TENSOR_DTYPE_FP16:
            return 1;
        case TENSOR_DTYPE_BF16:
            return 2;
        default:
            return 0;
    }
}

inline Status LayerNormV4CommonTiling(TilingTensor xTensor,
                                      TilingTensor normalizedShapeTensor,
                                      TilingTensor gammaTensor,
                                      TilingTensor betaTensor,
                                      float epsilon,
                                      LayerNormV4CommonTilingData* tiling,
                                      uint32_t xDtype,
                                      uint32_t gammaDtype,
                                      uint32_t betaDtype) {
    if (tiling == nullptr) {
        return puts("tiling ptr is null"), WRONG_STATUS;
    }

    auto xShape = xTensor.GetShape();
    size_t xDimNum = xTensor.size();

    // normalized_shape can be 0-D (scalar) or 1-D. A 0-D tensor means the
    // last axis is normalized.
    uint64_t normalizedShapeLen = (normalizedShapeTensor.size() == 0) ? 1 : normalizedShapeTensor.GetNumel();
    if (xDimNum < normalizedShapeLen) {
        return puts("x dim num less than normalized_shape len!"), WRONG_STATUS;
    }
    if (normalizedShapeLen == 0) {
        return puts("normalized_shape len is zero!"), WRONG_STATUS;
    }

    // Compute leading-dim product (M, rows) and trailing-dim product (N, cols).
    uint64_t numRowTmp = 1;
    uint64_t numColTmp = 1;
    size_t splitDim = xDimNum - static_cast<size_t>(normalizedShapeLen);
    for (size_t i = 0; i < splitDim; ++i) {
        if (xShape[i] == 0) {
            return puts("x leading dim is zero!"), WRONG_STATUS;
        }
        if (numRowTmp > UINT_MAX / xShape[i]) {
            return puts("numRowTmp overflow!"), WRONG_STATUS;
        }
        numRowTmp *= xShape[i];
    }
    for (size_t i = splitDim; i < xDimNum; ++i) {
        if (xShape[i] == 0) {
            return puts("x normalized dim is zero!"), WRONG_STATUS;
        }
        if (numColTmp > UINT_MAX / xShape[i]) {
            return puts("numColTmp overflow!"), WRONG_STATUS;
        }
        numColTmp *= xShape[i];
    }

    uint32_t numRow = static_cast<uint32_t>(numRowTmp);
    uint32_t numCol = static_cast<uint32_t>(numColTmp);
    if (numCol == 0) {
        return puts("numCol is zero!"), WRONG_STATUS;
    }

    // Optional gamma/beta: an empty tensor means the parameter is absent.
    uint32_t gammaNullPtr = (gammaTensor.GetNumel() == 0) ? 1 : 0;
    uint32_t betaNullPtr = (betaTensor.GetNumel() == 0) ? 1 : 0;

    if (!gammaNullPtr) {
        if (gammaTensor.size() != normalizedShapeLen) {
            return puts("gamma rank mismatch normalized_shape!"), WRONG_STATUS;
        }
        auto gammaShape = gammaTensor.GetShape();
        for (size_t i = 0; i < normalizedShapeLen; ++i) {
            if (gammaShape[i] != xShape[splitDim + i]) {
                return puts("gamma shape invalid!"), WRONG_STATUS;
            }
        }
    }
    if (!betaNullPtr) {
        if (betaTensor.size() != normalizedShapeLen) {
            return puts("beta rank mismatch normalized_shape!"), WRONG_STATUS;
        }
        auto betaShape = betaTensor.GetShape();
        for (size_t i = 0; i < normalizedShapeLen; ++i) {
            if (betaShape[i] != xShape[splitDim + i]) {
                return puts("beta shape invalid!"), WRONG_STATUS;
            }
        }
    }

    // The Common path in ops-nn is registered for same-dtype x/weight only.
    if (!gammaNullPtr && gammaDtype != xDtype) {
    if (!(xDtype == TENSOR_DTYPE_BF16 && gammaDtype == TENSOR_DTYPE_FLOAT)) {
        return puts("Common path only supports gamma dtype same as x or x=BF16/weight=F32!"), WRONG_STATUS;
    }
}
    if (!betaNullPtr && betaDtype != xDtype) {
    if (!(xDtype == TENSOR_DTYPE_BF16 && betaDtype == TENSOR_DTYPE_FLOAT)) {
        return puts("Common path only supports beta dtype same as x or x=BF16/weight=F32!"), WRONG_STATUS;
    }
}

    uint32_t tilingKey;
    if (xDtype == TENSOR_DTYPE_BF16 && !gammaNullPtr && gammaDtype == TENSOR_DTYPE_FLOAT) {
    tilingKey = LAYER_NORM_V4_COMMON_KEY_MIXED_BF16;  // 710
} else {
    uint32_t dtypeKey = GetDTypeKey(xDtype);
    tilingKey = LAYER_NORM_V4_COMMON_KEY_BASE + dtypeKey;
}

    // Block distribution: each core gets a contiguous row block.
    uint32_t numBlocks = (numRow <= AICORE_NUM) ? numRow : AICORE_NUM;
    if (numBlocks == 0) {
        numBlocks = 1;
    }

    // Sanity check: a single row must fit into the UB budget used by the
    // Common kernel (two fp32 tiles plus scratch). This mirrors the check in
    // ops-nn LayerNormV4CommonTiling::DoOpTiling.
    uint32_t usedUb = UB_SIZE_TOTAL - OTHERS_UB_SIZE;
    uint32_t maxTileLenFloat = usedUb / SIZE_OF_FLOAT;
    uint32_t maxRow = maxTileLenFloat / 2;
    if (numCol > maxRow) {
        return puts("colSize too large for Common path UB budget!"), WRONG_STATUS;
    }

    tiling->numBlocks = static_cast<int64_t>(numBlocks);
    tiling->colSize = numCol;
    tiling->rowSize = numRow;
    tiling->eps = epsilon;
    tiling->space = UB_SIZE_TOTAL;
    tiling->coefficient = 1.0f / static_cast<float>(numCol);
    tiling->nullptrGamma = gammaNullPtr;
    tiling->nullptrBeta = betaNullPtr;
    tiling->tilingKey = tilingKey;

    return OK_STATUS;
}

#endif // __CCE_AICORE__

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_LAYER_NORM_V4_H_
