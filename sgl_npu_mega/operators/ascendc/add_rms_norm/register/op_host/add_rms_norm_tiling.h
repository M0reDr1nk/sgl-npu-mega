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
 * \file add_rms_norm_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_

#include <cstdint>
#include <climits>
#include <cstdio>
#include <iostream>
#include "rms_norm_tiling_data.h"


//using Status = uint32_t;
//constexpr uint32_t UB_SIZE = 192 * 1024;

struct AddRmsNormForwardTilingData{
    uint32_t numRow;
    uint32_t numCol;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t tilingkey;
};

//struct TilingTensor{
//    uint64_t DimCnt;
//    std::vector<uint32_t>info;
//    uint32_t* GetShape()
//    {
//        return info.data();
//    }
//    uint64_t size()
//    {
//        return DimCnt;
//    }
//    uint64_t GetNumel()
//    {
//        uint64_t res=1;
//        for(int i = 0; i < DimCnt; ++i){
//            res *= info[i];
//            if(res > UINT_MAX)return -1;
//        }
//        return res;
//    }
//    TilingTensor(){};
//    TilingTensor(uint64_t DimCnt_, std::vector<uint32_t>info_) : DimCnt(DimCnt_), info(info_){}
//};

//template <typename T>
//static T CeilDiv(T x, T y)
//{
//    return y == 0 ? x : (x + y - 1) / y;
//}
//
//constexpr uint32_t DTYPE_KEY_FP16 = 1;
//constexpr uint32_t DTYPE_KEY_FP32 = 2;
//constexpr uint32_t DTYPE_KEY_BF16 = 3;
//constexpr uint32_t DTYPE_KEY_WEIGHT = 10;
//constexpr uint32_t UB_FACTOR_B16 = 12288;
//constexpr uint32_t UB_FACTOR_B32 = 10240;
//constexpr uint32_t UB_FACTOR_B16_split = 12096;
//constexpr uint32_t UB_FACTOR_B32_split = 9696;
//constexpr uint32_t GAMMA_INDEX = 1;
//constexpr uint32_t WRONG_STATUS = 1;
//constexpr uint32_t OK_STATUS = 0;
//constexpr uint32_t TENSOR_DTYPE_FLOAT = 1;
//constexpr uint32_t TENSOR_DTYPE_BF16 = 2;


#define UB_FACTOR_B16_split 12096
#define UB_FACTOR_B32_split 9696
#define MODE_NORMAL  0
#define MODE_SPLIT_D  1
#define MODE_MERGE_N  2
#define MODE_SINGLE_N  3
#define MODE_MULTI_N  4
#define BLOCK_ALIGN_NUM  16
#define FLOAT_BLOCK_ALIGN_NUM  8
#define SMALL_REDUCE_NUM  2000
#define FP32_WEIGHT 24
#define OTHER_WEIGHT 18
#define DIV_FACTOR 260
#define FLOAT_PER_REPEAT 64
#define USE_SIZE 256
#define NUM  2
inline Status AddRmsNormTiling(TilingTensor xTensor,TilingTensor gammaTensor,
                        const float epsilon, AddRmsNormForwardTilingData *tiling_, uint32_t dtype)
{
    if(tiling_==nullptr)return puts("tiling ptr is null"), WRONG_STATUS;
    auto xShape = xTensor.GetShape();
    auto gammaShape = gammaTensor.GetShape();
    uint32_t ubFactor = UB_FACTOR_B16;
    // uint32_t numCore = 20;
    uint32_t numCol = static_cast<uint32_t>(gammaTensor.GetNumel());
    float avgFactor = (numCol == 0) ? 0 : 1.0 / numCol;
    size_t xDimNum = xTensor.size();
    size_t gammaDimNum = gammaTensor.size();
    int64_t numRowTmp = 1;
    int32_t startDim = xDimNum - gammaDimNum;
    if(startDim<0)return puts("x's dim should greater than gamma's dim!"), WRONG_STATUS;
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        if(xShape[i] > 0 && numRowTmp <= UINT_MAX / xShape[i])numRowTmp *= xShape[i];
        else return puts("numRowTmp is invalid!"), WRONG_STATUS;
    }
    for (size_t i = startDim; i < xDimNum; i++) {
        if(xShape[i] != gammaShape[i - startDim])return puts("gamma shape invalid!"), WRONG_STATUS;
    }
    uint32_t numRow = static_cast<uint32_t>(numRowTmp);
    uint32_t numCore = std::min(numRow, (uint32_t)16); // max tile count is 16
    uint32_t blockFactor = 1;
    uint32_t tileNum = CeilDiv(numRow, numCore * blockFactor);
    blockFactor *= tileNum;

    uint32_t rowFactor = 64;
    auto dataType = dtype;
    uint32_t dataPerBlock = BLOCK_ALIGN_NUM;
    uint32_t dtypeKey = DTYPE_KEY_FP16;
    if (dataType == TENSOR_DTYPE_FLOAT) {
        dtypeKey = DTYPE_KEY_FP32;
        ubFactor = UB_FACTOR_B32;
        dataPerBlock = FLOAT_BLOCK_ALIGN_NUM;
    }
    if (dataType == TENSOR_DTYPE_BF16) {
        dtypeKey = DTYPE_KEY_BF16;
        dataPerBlock = BLOCK_ALIGN_NUM;
    }
    uint32_t ubSize = 192 * 1024;
    const uint32_t numColAlign = CeilDiv(numCol, dataPerBlock) * dataPerBlock;
    uint32_t modeKey = MODE_NORMAL;
    if (numCol > ubFactor) {
        modeKey = MODE_SPLIT_D;
        ubFactor = (dataType == TENSOR_DTYPE_BF16) ? UB_FACTOR_B32_split : UB_FACTOR_B16_split;
        uint32_t colTileNum = CeilDiv(numCol, ubFactor) ;
        ubFactor = CeilDiv(numCol, dataPerBlock * colTileNum) * dataPerBlock; 
    } else if (blockFactor == 1 ) {
        modeKey = MODE_SINGLE_N;
    } else if (numColAlign <= SMALL_REDUCE_NUM) {
        modeKey = MODE_MERGE_N;
        uint64_t numColAlignWeight = (dtypeKey == DTYPE_KEY_FP32) ? FP32_WEIGHT : OTHER_WEIGHT;
        rowFactor = static_cast<uint32_t>(ubSize) /
                    (numColAlign * static_cast<uint32_t>(numColAlignWeight) + static_cast<uint32_t>(DIV_FACTOR));
        ubFactor = rowFactor * numColAlign;
    } else if (dtypeKey == DTYPE_KEY_FP16 && numCol == numColAlign) {
        modeKey = MODE_MULTI_N;
        rowFactor = (static_cast<uint32_t>(ubSize) - static_cast<uint32_t>(USE_SIZE) -
                     numColAlign * static_cast<uint32_t>(NUM)) /
                    (numColAlign * BLOCK_ALIGN_NUM + static_cast<uint32_t>(FLOAT_PER_REPEAT));
        ubFactor = rowFactor * numColAlign;
        if (rowFactor == 0U) {
            modeKey = MODE_NORMAL;
            rowFactor = FLOAT_PER_REPEAT;
            ubFactor = UB_FACTOR_B16;
        }
    }

    uint32_t tilingKey = dtypeKey * DTYPE_KEY_WEIGHT + modeKey;
    
    tiling_->numRow = numRow;
    tiling_->numCol = numCol;
    tiling_->blockFactor = blockFactor;
    tiling_->rowFactor = rowFactor;
    tiling_->ubFactor = ubFactor;
    tiling_->epsilon = epsilon;
    tiling_->avgFactor = avgFactor;
    tiling_->tilingkey = tilingKey;
    return OK_STATUS;

}  // namespace optiling

#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_
