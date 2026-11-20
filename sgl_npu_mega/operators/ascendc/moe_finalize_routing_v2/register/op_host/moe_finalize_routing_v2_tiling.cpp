/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_finalize_routing_v2_tiling.cc
 * \brief
 */
#include "moe_finalize_routing_v2_tiling.h"
#include <cstdio>
#include <vector>
#include <cstddef>
//#include "error/ops_error.h"
//#include "tiling/tiling_templates_registry.h"


using namespace std;
//using namespace ge;
//using namespace AscendC;

namespace TileOps {

static const int64_t WORKSPACE_SIZE_V2 = 16 * 1024 * 1024;
static const int64_t ONE_BLK_SIZE_V2 = 32;
static const size_t TIMES_V2 = 2;
static const size_t TRIPLE_BUFFER_V2 = 3; // 当数据类型为BF16时转为float类型计算，部分输入所需内存为原来的3倍
static const size_t DOUBLE_BUFFER_V2 = 2; // 启动double buffer
static const int64_t H_SIZE_PER_SLICE_V2 = 256; // 切H后，每一块的H大小
static const int64_t INT_NUM_OF_BYTES_V2 = 4;
static const int64_t UNROLL_TIMES_WITH_K2_V2 = 2;
static const int64_t UNROLL_TIMES_WITH_K4_V2 = 4;
static const int64_t BOUND_K_V2 = 256;
static const int64_t ALIGNED_H_V2 = 512;
static const int64_t NETWORKSIZE2_V2 = 5120;


static const size_t INDEX_IN_EXPAND_PERMUTED_ROWS_V2 = 0;
static const size_t INDEX_IN_EXPANDED_SRC_TO_DST_ROW_V2 = 1;
static const size_t INDEX_IN_SKIP1_V2 = 2;
static const size_t INDEX_IN_SKIP2_V2 = 3;
static const size_t INDEX_IN_BIAS_V2 = 4;
static const size_t INDEX_IN_SCALES_V2 = 5;
static const size_t INDEX_IN_EXPERT_FOR_SOURCE_ROW_V2 = 6;
static const size_t INDEX_OUT = 0;
static const size_t INPUT_NUM_V2 = 7;
static const size_t SHAPE_SIZE_V2 = 2;
static const size_t SHAPE_SIZE_V3 = 3;
static const int64_t STRIDE_BLOCK_LIMIT_V2 = numeric_limits<uint32_t>::max() / sizeof(int32_t);
static const int64_t DROP_MODE_VALUE_0 = 0;
static const int64_t DROP_MODE_VALUE_1 = 1;
static const int64_t DROP_MODE_VALUE_2 = 2;
static const int64_t DROP_MODE_VALUE_3 = 3;
static const size_t DIM_INDEX_0 = 0;
static const size_t DIM_INDEX_1 = 1;
static const size_t DIM_INDEX_2 = 2;

inline static int64_t AlignParamV2(const int64_t param, const int32_t typeSize)
{
    return ((param * typeSize + ONE_BLK_SIZE_V2 - 1) / ONE_BLK_SIZE_V2 * ONE_BLK_SIZE_V2) / typeSize;
}

GraphStatus MoeFinalizeRoutingTilingV2::Init(MoeFinalizeRoutingV2InputShapes inputs, int64_t tileNums, int64_t ubSize, DataType dataType)
{
    // context_ = context;
    ShapeParamsV2 params;
    if (CheckParamsShape(inputs) != GraphStatus::GRAPH_SUCCESS) {
        printf("MoeFinalizeRoutingTilingV2 check shape fail.");
        return GraphStatus::GRAPH_FAILED;
    }

    if (SetPlatformInfo(tileNums, ubSize) != GraphStatus::GRAPH_SUCCESS) {
        printf("MoeFinalizeRoutingTilingV2 get platform info fail.");
        return GraphStatus::GRAPH_FAILED;
    }

    if (SetParamInfo(inputs, dataType) != GraphStatus::GRAPH_SUCCESS) {
        printf("MoeFinalizeRoutingTilingV2 get input param info fail.");
        return GraphStatus::GRAPH_FAILED;
    }
    return GraphStatus::GRAPH_SUCCESS;
}

GraphStatus MoeFinalizeRoutingTilingV2::SetPlatformInfo(int64_t tileNums, int64_t ubSize)
{
    totalCoreNum_ = tileNums;
    ubSize_ = ubSize;
    return GraphStatus::GRAPH_SUCCESS;
}

GraphStatus MoeFinalizeRoutingTilingV2::SetParamInfo(MoeFinalizeRoutingV2InputShapes inputs, DataType dataType)
{
    // 获取bias的Shape
    biasRowNum_ = 0;

    if (inputs.biasOptionalShape.size()!= 0) {
        biasRowNum_ = inputs.biasOptionalShape[DIM_INDEX_0];
    }

    // 获取skip1的输入数据类型
//    auto expandedXInputDesc = context_->GetInputDesc(INDEX_IN_EXPAND_PERMUTED_ROWS_V2);
//    OPS_LOG_E_IF_NULL(context_, expandedXInputDesc, return GraphStatus::GRAPH_FAILED);
    dataType_ = dataType;
    if (dataType == DataType::FLOAT16 || dataType == DataType::BF16) {
        inputDataTypeSize_ = 2;
    } else {
        inputDataTypeSize_ = 4;
    }

    // skip2是否为空，为空时不需要buffer分配
//    auto skip2Input = params.x2Shape;
    skip2IsNull_ =  inputs.x2OptionalShape.size() == 0 ? 1 : 0;
    skip1IsNull_ = inputs.x1OptionalShape.size() == 0? 1 : 0;
    biasIsNull_ =  inputs.biasOptionalShape.size() == 0? 1 : 0;
    scalesIsNull_ =  inputs.scalesOptionalShape.size() == 0? 1 : 0;
    return GraphStatus::GRAPH_SUCCESS;
}

GraphStatus MoeFinalizeRoutingTilingV2::CheckParamsShape(MoeFinalizeRoutingV2InputShapes inputShapes)
{
    offset_ = 0;

//    auto expandedXShapePtr = context_->GetInputShape(INDEX_IN_EXPAND_PERMUTED_ROWS_V2);
//    OPS_ERR_IF(expandedXShapePtr == nullptr,
//        OPS_LOG_E(context_->GetNodeName(), "expandedXShapePtr is nullptr."),
//        return GraphStatus::GRAPH_FAILED);
    auto expandedXShape = inputShapes.expandedXShape;

//    auto expandedRowIdxShapePtr = context_->GetInputShape(INDEX_IN_EXPANDED_SRC_TO_DST_ROW_V2);
//    OPS_ERR_IF(expandedRowIdxShapePtr == nullptr,
//        OPS_LOG_E(context_->GetNodeName(), "expandedRowIdxShapePtr is nullptr."),
//        return GraphStatus::GRAPH_FAILED);
    auto expandedRowIdxShape = inputShapes.expandedRowIdxShape;

//    auto x1Shape = context_->GetOptionalInputShape(INDEX_IN_SKIP1_V2);
    auto x1Shape = inputShapes.x1OptionalShape;

//    auto x2Shape = context_->GetOptionalInputShape(INDEX_IN_SKIP2_V2);
    auto x2Shape = inputShapes.x2OptionalShape;

//    auto biasShape = context_->GetOptionalInputShape(INDEX_IN_BIAS_V2);
    auto biasShape = inputShapes.biasOptionalShape;

//    auto scalesShape = context_->GetOptionalInputShape(INDEX_IN_SCALES_V2);
    auto scalesShape = inputShapes.scalesOptionalShape;

//    auto expandedExpertIdxShape = context_->GetOptionalInputShape(INDEX_IN_EXPERT_FOR_SOURCE_ROW_V2);
    auto expandedExpertIdxShape = inputShapes.expertIdxOptionalShape;

    /*
    auto yShapePtr = context_->GetOutputShape(0)
    OPS_ERR_IF(yShapePtr == nullptr,
        OPS_LOG_E(context_->GetNodeName(), "yShapePtr is nullptr."),
        return GraphStatus::GRAPH_FAILED);
    auto yShape = yShapePtr->GetStorageShape();
    */
    auto yShape = inputShapes.outShape;

    /*
    auto attrsPtr = context_->GetAttrs();
    OPS_ERR_IF(attrsPtr == nullptr,
        OPS_LOG_E(context_->GetNodeName(), "attrsPtr is nullptr."),
        return GraphStatus::GRAPH_FAILED);
    dropPadMode_ = *(attrsPtr->GetAttrPointer<int64_t>(0));
    */
    dropPadMode_ = inputShapes.dropPadModeOptional;

//    params.expandedXShape = expandedXShapePtr;
//    params.x1Shape = x1Shape;
//    params.x2Shape = x2Shape;
//    params.biasShape = biasShape;
//    params.scalesShape = scalesShape;
//    params.expandedRowIdxShape = expandedRowIdxShapePtr;

//    OPS_ERR_IF(dropPadMode_ < DROP_MODE_VALUE_0 || dropPadMode_ > DROP_MODE_VALUE_3, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
//        "the value of drop_pad_mode should be [0,3]."), return GraphStatus::GRAPH_FAILED);
    if (dropPadMode_ < DROP_MODE_VALUE_0 || dropPadMode_ > DROP_MODE_VALUE_3) {
        printf("the value of drop_pad_mode should be [0,3]. \n");
        return GraphStatus::GRAPH_FAILED;
    }

//    OPS_ERR_IF(expandedRowIdxShape.GetDimNum() != 1, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
//        "the expanded_row_idx of input should be 1D tensor."), return GraphStatus::GRAPH_FAILED);
    if (expandedRowIdxShape.size() != 1) {
        printf("the expanded_row_idx of input should be 1D tensor. \n");
        return GraphStatus::GRAPH_FAILED;
    }

//    int64_t nk = expandedRowIdxShape.GetDim(DIM_INDEX_0);
    int64_t nk = expandedRowIdxShape[DIM_INDEX_0];
    k_ = 1;
    /*
     *     if (scalesShape != nullptr) {
        OPS_ERR_IF(scalesShape->GetStorageShape().GetDimNum() != SHAPE_SIZE_V2, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "the scales of input should be 2D tensor."), return GraphStatus::GRAPH_FAILED);
        k_ = (params.scalesShape)->GetStorageShape().GetDim(DIM_INDEX_1);

        OPS_ERR_IF(k_ == 0,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),"K can not be 0."),
            return GraphStatus::GRAPH_FAILED);
    }
     */
    if (!scalesShape.empty()) {
        if (scalesShape.size() != SHAPE_SIZE_V2) {
            printf("the scales of input should be 2D tensor. \n");
            return GraphStatus::GRAPH_FAILED;
        }
        k_ = inputShapes.scalesOptionalShape[DIM_INDEX_1];
        if (k_ == 0) {
            printf("K can not be 0. \n");
            return GraphStatus::GRAPH_FAILED;
        }
    }

    int64_t n = nk / k_;
    totalRowNum_ = n;
    int64_t e = 0;

    /*
    if (dropPadMode_ == DROP_MODE_VALUE_0 || dropPadMode_ == DROP_MODE_VALUE_2) {
        OPS_ERR_IF(expandedXShape.GetDimNum() != SHAPE_SIZE_V2, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "the expanded_x of input should be 2D tensor when drop_pad_mode is 0 or 2."), return GraphStatus::GRAPH_FAILED);
        OPS_ERR_IF(nk != expandedXShape.GetDim(DIM_INDEX_0), OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "the dim 0 of expanded_x should be %ld when drop_pad_mod is 0 or 2", nk), return GraphStatus::GRAPH_FAILED);
        h_ = expandedXShape.GetDim(DIM_INDEX_1);
    } else {
        OPS_ERR_IF(expandedXShape.GetDimNum() != SHAPE_SIZE_V3, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "the expanded_x of input should be 3D tensor when drop_pad_mode is 1 or 3."), return GraphStatus::GRAPH_FAILED);
        e = expandedXShape.GetDim(DIM_INDEX_0);
        h_ = expandedXShape.GetDim(DIM_INDEX_2);
    }
    */
    if (dropPadMode_ == DROP_MODE_VALUE_0 || dropPadMode_ == DROP_MODE_VALUE_2) {
        if (expandedXShape.size() != SHAPE_SIZE_V2) {
            printf("the expanded_x of input should be 2D tensor when drop_pad_mode is 0 or 2. \n");
            return GraphStatus::GRAPH_FAILED;
        }
        if (nk != expandedXShape[DIM_INDEX_0]) {
            printf("the dim 0 of expanded_x should be %ld when drop_pad_mod is 0 or 2. \n", nk);
            return GraphStatus::GRAPH_FAILED;
        }
        h_ = expandedXShape[DIM_INDEX_1];
    } else {
        if (expandedXShape.size() != SHAPE_SIZE_V3) {
            printf("the expanded_x of input should be 3D tensor when drop_pad_mode is 1 or 3. \n");
            return GraphStatus::GRAPH_FAILED;
        }
        e = expandedXShape[DIM_INDEX_0];
        h_ = expandedXShape[DIM_INDEX_2];
    }

    // [O] check x1
    if (!x1Shape.empty()) {
        if (x1Shape.size() != SHAPE_SIZE_V2) {
            printf("the x1 of input should be 2D tensor.. \n");
            return GraphStatus::GRAPH_FAILED;
        }
        if (n != x1Shape[DIM_INDEX_0]) {
            printf("the dim 0 of x1 should be %ld.\n", n);
            return GraphStatus::GRAPH_FAILED;
        }
        if (h_ != x1Shape[DIM_INDEX_1]) {
            printf("the dim 1 of x1 should be %ld.", h_);
            return GraphStatus::GRAPH_FAILED;
        }
    }

    // [O] check x2
    if (!x2Shape.empty()) {
        if (x1Shape.empty()) {
            printf("In the case of x1 parameter is not input, x2 parameter can't be inputted either.");
            return GraphStatus::GRAPH_FAILED;
        }
        if (x2Shape.size() != SHAPE_SIZE_V2) {
            printf("the x2 of input should be 2D tensor.");
            return GraphStatus::GRAPH_FAILED;
        }
        if (n != x2Shape[DIM_INDEX_0]) {
            printf("the dim 0 of x2 should be %ld.", n);
            return GraphStatus::GRAPH_FAILED;
        }
        if (h_ != x2Shape[DIM_INDEX_1]) {
            printf("the dim 1 of x2 should be %ld.", h_);
            return GraphStatus::GRAPH_FAILED;
        }
    }

   // check bias
    if (!biasShape.empty()) {
        if (expandedExpertIdxShape.empty()) {
            printf("the expert_idx must exist when bias exist.");
            return GraphStatus::GRAPH_FAILED;
        }
        if (biasShape.size() != SHAPE_SIZE_V2) {
            printf("the bias of input should be 2D tensor.");
            return GraphStatus::GRAPH_FAILED;
        }
        if (dropPadMode_ == DROP_MODE_VALUE_1 || dropPadMode_ == DROP_MODE_VALUE_3) {
            if (e != biasShape[DIM_INDEX_0]) {
                printf("the dim 0 of bias should be %ld when drop_pad_mode is 1 or 3.", e);
                return GraphStatus::GRAPH_FAILED;
            }
        } else {
            e = biasShape[DIM_INDEX_0];
        }
        if (h_ != biasShape[DIM_INDEX_1]) {
            printf("the dim 1 of bias should be %ld.", h_);
            return GraphStatus::GRAPH_FAILED;
        }
    }

    // check expert_idx
    if (!expandedExpertIdxShape.empty()) {
        if (expandedExpertIdxShape.size() != SHAPE_SIZE_V2) {
            printf("the expert_idx of input should be 2D tensor.");
            return GraphStatus::GRAPH_FAILED;
        }
        if (n != expandedExpertIdxShape[DIM_INDEX_0]) {
            printf("the dim 0 of expert_idx should be %ld.", n);
            return GraphStatus::GRAPH_FAILED;
        }
        if (k_ != expandedExpertIdxShape[DIM_INDEX_1]) {
            printf("the dim 1 of expert_idx should be %ld.", k_);
            return GraphStatus::GRAPH_FAILED;
        }
    }

    if (!biasShape.empty() && !expandedExpertIdxShape.empty()){
        if (biasShape[DIM_INDEX_0] < expandedExpertIdxShape[DIM_INDEX_1]) {
            printf("E should be larger than or equal to K.");
            return GraphStatus::GRAPH_FAILED;
        }
    }

    if (!biasShape.empty()){
        if (biasShape[DIM_INDEX_0] == 0) {
            printf("E can not be 0.");
            return GraphStatus::GRAPH_FAILED;
        }
    }

    // check output
    if (yShape.size() != SHAPE_SIZE_V2) {
        printf("the y should be 2D tensor.");
        return GraphStatus::GRAPH_FAILED;
    }

//    auto outputDesc = context_->GetOutputDesc(INDEX_OUT);
//    OPS_LOG_E_IF_NULL(context_, outputDesc, return GraphStatus::GRAPH_FAILED);
//    auto expandedXInputDesc = context_->GetInputDesc(INDEX_IN_EXPAND_PERMUTED_ROWS_V2);
//    OPS_LOG_E_IF_NULL(context_, expandedXInputDesc, return GraphStatus::GRAPH_FAILED);
//    OPS_ERR_IF(expandedXInputDesc->GetDataType() != outputDesc->GetDataType(), OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
//        "the dtype of y should be same with expanded_x."), return GraphStatus::GRAPH_FAILED);

    if (n != yShape[DIM_INDEX_0]) {
        printf("the dim 0 of output should be %ld.", n);
        return GraphStatus::GRAPH_FAILED;
    }

    if (h_ != yShape[DIM_INDEX_1]) {
        printf("the dim 1 of output should be %ld.", h_);
        return GraphStatus::GRAPH_FAILED;
    }
    return GraphStatus::GRAPH_SUCCESS;
}

void MoeFinalizeRoutingTilingV2::GetTilingData(MoeFinalizeRoutingV2TilingData& tilingData) const
{
    tilingData.totalCoreNum = totalCoreNum_;
    tilingData.usedCoreNum = usedCoreNum_;
    tilingData.skip2IsNull = skip2IsNull_;
    tilingData.biasRowNum = biasRowNum_;
    tilingData.totalRowNum = totalRowNum_;
    tilingData.H = h_;
    tilingData.normalH = normalH_;
    tilingData.unnormalH = unnormalH_;
    tilingData.hSliceNum = hSliceNum_;
    tilingData.normalK = normalK_;
    tilingData.unnormalK = unnormalK_;
    tilingData.kSliceNum = kSliceNum_;
    tilingData.K = k_;
    tilingData.normalCoreHandleNum = normalCoreHandleNum_;
    tilingData.normalCoreLoopNum = normalCoreLoopNum_;
    tilingData.normalCoreHandleNumPerLoop = normalCoreHandleNumPerLoop_;
    tilingData.normalCoreHandleNumTailLoop = normalCoreHandleNumTailLoop_;
    tilingData.tailCoreHandleNum = tailCoreHandleNum_;
    tilingData.tailCoreLoopNum = tailCoreLoopNum_;
    tilingData.tailCoreHandleNumPerLoop = tailCoreHandleNumPerLoop_;
    tilingData.tailCoreHandleNumTailLoop = tailCoreHandleNumTailLoop_;
    tilingData.skip1IsNull = skip1IsNull_;
    tilingData.scalesIsNull = scalesIsNull_;
    tilingData.dropPadMode = dropPadMode_;
    tilingData.workSpaceSize = WORKSPACE_SIZE_V2;
    tilingData.nHParallelMode = nHParallelMode_;
    // Standalone tiling callers do not provide a separate scales dtype.  Keep
    // the historical same-as-activation behavior; the operator registration
    // path overwrites this with the actual input[5] dtype.
    tilingData.scalesDataType = static_cast<int64_t>(dataType_);
}

void MoeFinalizeRoutingTilingV2::CutH()
{
    // int32类型，k按照32字节对齐后的列数
    int64_t alignIntK = AlignParamV2(k_, INT_NUM_OF_BYTES_V2);
    // 输入数据类型，k按照32字节对齐后的列数
    int64_t alignK = AlignParamV2(k_, inputDataTypeSize_);
    // 如果K大于256，直接从gm中取值，不需要占用buffer
    if (k_ > BOUND_K_V2) {
        alignIntK = BOUND_K_V2;
        alignK = BOUND_K_V2;
        normalK_ = BOUND_K_V2;
        kSliceNum_ = (k_ + normalK_ - 1) / normalK_;
        unnormalK_ = k_ - k_ / normalK_ * normalK_;
        unnormalK_ = unnormalK_ == 0 ? normalK_ : unnormalK_;
    }
    int64_t skip2IsNeedBuffer = (skip2IsNull_ == 1 ? 0 : 1);
    int64_t biasIsNeedBuffer = (biasIsNull_ == 1 ? 0 : 1);
    int64_t unrollTimes = UNROLL_TIMES_WITH_K2_V2;
    if (k_ == UNROLL_TIMES_WITH_K4_V2) {
        unrollTimes = UNROLL_TIMES_WITH_K4_V2;
    }
    if (dataType_ != DataType::BF16) {
        normalH_ = (ubSize_ - alignIntK * INT_NUM_OF_BYTES_V2 - alignK * inputDataTypeSize_) /
            (1 + skip2IsNeedBuffer + 1 + unrollTimes * biasIsNeedBuffer + unrollTimes + 1) / 
            ONE_BLK_SIZE_V2 * ONE_BLK_SIZE_V2 / inputDataTypeSize_;
    } else {
        normalH_ = (ubSize_ - alignIntK * INT_NUM_OF_BYTES_V2 - alignK * inputDataTypeSize_) /
            (TRIPLE_BUFFER_V2 + skip2IsNeedBuffer * TRIPLE_BUFFER_V2 + 1 + (unrollTimes *
            biasIsNeedBuffer + unrollTimes) * TRIPLE_BUFFER_V2) / ONE_BLK_SIZE_V2 * ONE_BLK_SIZE_V2 / inputDataTypeSize_;
    }
    // H切分后，切了多少次
    hSliceNum_ = (h_ + normalH_ - 1) / normalH_ - 1;
    // H切分后，最后一个块的列数
    unnormalH_ = h_ - h_ / normalH_ * normalH_;
    unnormalH_ = unnormalH_ == 0 ? normalH_ : unnormalH_;
    normalCoreLoopNum_ = normalCoreHandleNum_ * (hSliceNum_ + 1);

    // 非尾核，每个核，非尾Loop，每次loop需要处理的skip1行数 (每次loop处理的行数，尽量用满inputUbSize)
    normalCoreHandleNumPerLoop_ = 1;
    // 非尾核，每个核，尾Loop需要处理的skip1行数
    normalCoreHandleNumTailLoop_ = 1;
    // 尾核，非尾Loop需要处理的skip1行数
    tailCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop_, tailCoreHandleNum_);
    // 尾核，非尾loop需要的循环次数
    tailCoreLoopNum_ = (tailCoreHandleNumPerLoop_ == 0) ? 0 : tailCoreHandleNum_ * (hSliceNum_ + 1);
    // 尾核，尾Loop需要处理的skip1行数
    tailCoreHandleNumTailLoop_ = tailCoreHandleNumPerLoop_;

    // GLM decode on A5 uses the generic BF16 CutH kernel (K=8, H=6144).
    // Keep A3 on its original token-only schedule: Qwen A3 also has BF16/K=8
    // decode shapes, but the c220 path has different runtime characteristics.
#ifdef ENABLE_PLATFORM_A5
    const int64_t hSliceCount = hSliceNum_ + 1;
    if (dataType_ == DataType::BF16 &&
        k_ != UNROLL_TIMES_WITH_K2_V2 && k_ != UNROLL_TIMES_WITH_K4_V2 &&
        totalRowNum_ < totalCoreNum_ && hSliceCount > 1) {
        nHParallelMode_ = 1;
        usedCoreNum_ = min(totalRowNum_ * hSliceCount, totalCoreNum_);
    }
#endif
}

GraphStatus MoeFinalizeRoutingTilingV2::LoadHKAndCalcTiling()
{
    // int32类型，k按照32字节对齐后的列数
    int64_t alignIntK = AlignParamV2(k_, INT_NUM_OF_BYTES_V2);
    // 输入数据类型，k按照32字节对齐后的列数
    int64_t alignK = AlignParamV2(k_, inputDataTypeSize_);

    // 输入数据类型，h按照32字节对齐后的列数
    int64_t alignH = AlignParamV2(h_, inputDataTypeSize_);
    int64_t skip2IsNeedBuffer = (skip2IsNull_ == 1) ? 0 : 1;
    int64_t biasIsNeedBuffer = (biasIsNull_ == 1) ? 0 : 1;
    // bias和expandedPermutedRows所占的内存大小总和
    int64_t biasAndPermutedRowsBytesSum = (alignH * biasIsNeedBuffer + alignH) * inputDataTypeSize_ * DOUBLE_BUFFER_V2;
    // skip1,skip2,out在单行的情况下所占的内存大小总和
    int64_t skip1Skip2OutBytesSumPerRow = (alignH + alignH * skip2IsNeedBuffer + alignH + alignH) * 
                                           inputDataTypeSize_;
    if (dataType_ == DataType::BF16) {
        biasAndPermutedRowsBytesSum *= TRIPLE_BUFFER_V2;
        skip1Skip2OutBytesSumPerRow = (alignH * TRIPLE_BUFFER_V2 + alignH * skip2IsNeedBuffer * 
        TRIPLE_BUFFER_V2 + alignH) * inputDataTypeSize_;
    }

    // 每个loop可以处理的行数，尽可能将内存占满
    int64_t normalCoreHandleNumPerLoop = -1;
    // 如果K大于256，将对K进行切分，最大使用256个数的buffer
    if (k_ > BOUND_K_V2) {
        alignIntK = BOUND_K_V2;
        alignK = BOUND_K_V2;
        normalK_ = BOUND_K_V2;
        kSliceNum_ = (k_ + normalK_ - 1) / normalK_;
        unnormalK_ = k_ - k_ / normalK_ * normalK_;
        unnormalK_ = unnormalK_ == 0 ? normalK_ : unnormalK_;
        normalCoreHandleNumPerLoop = (ubSize_ - biasAndPermutedRowsBytesSum - alignIntK * INT_NUM_OF_BYTES_V2 -
            alignK * inputDataTypeSize_) / skip1Skip2OutBytesSumPerRow;
    } else {
        normalCoreHandleNumPerLoop = (ubSize_ - biasAndPermutedRowsBytesSum) / (alignIntK * INT_NUM_OF_BYTES_V2 +
            alignK * inputDataTypeSize_ + skip1Skip2OutBytesSumPerRow);
    }
    if (normalCoreHandleNumPerLoop <= 0) {
        return GraphStatus::GRAPH_FAILED; // 计算失败，需要切分H
    }
    // 非尾核，每个核，非尾Loop，每次loop需要处理的skip1行数 (每次loop处理的行数，尽量用满inputUbSize)
    normalCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop, normalCoreHandleNum_);
    // 非尾核，每个核的loop次数
    normalCoreLoopNum_ = (normalCoreHandleNum_ + normalCoreHandleNumPerLoop_ - 1) / normalCoreHandleNumPerLoop_;
    // 非尾核，每个核，尾Loop需要处理的skip1行数
    normalCoreHandleNumTailLoop_ = normalCoreHandleNum_ - (normalCoreLoopNum_ - 1) * normalCoreHandleNumPerLoop_;
    // 尾核，非尾Loop需要处理的skip1行数
    tailCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop_, tailCoreHandleNum_);
    // 尾核，非尾loop需要的循环次数
    tailCoreLoopNum_ = (tailCoreHandleNumPerLoop_ == 0) ? 0 :
        (tailCoreHandleNum_ + tailCoreHandleNumPerLoop_ - 1) / tailCoreHandleNumPerLoop_;
    // 尾核，尾Loop需要处理的skip1行数
    tailCoreHandleNumTailLoop_ = tailCoreHandleNum_ - (tailCoreLoopNum_ - 1) * tailCoreHandleNumPerLoop_;
    normalH_ = h_;
    unnormalH_ = h_;
    return GraphStatus::GRAPH_SUCCESS;
}

GraphStatus MoeFinalizeRoutingTilingV2::LoadBiasAndCalcTiling()
{
    if (k_ > BOUND_K_V2) {
        return GraphStatus::GRAPH_FAILED;
    }
    // int32类型，k按照32字节对齐后的列数
    int64_t alignIntK = AlignParamV2(k_, INT_NUM_OF_BYTES_V2);
    // 输入数据类型，k按照32字节对齐后的列数
    int64_t alignK = AlignParamV2(k_, inputDataTypeSize_);

    // 输入数据类型，h按照32字节对齐后的列数
    int64_t alignH = AlignParamV2(h_, inputDataTypeSize_);
    int64_t skip2IsNeedBuffer = (skip2IsNull_ == 1) ? 0 : 1;
    int64_t biasIsNeedBuffer = (biasIsNull_ == 1) ? 0 : 1;
    // bias和expandedPermutedRows,tmpbuff所占的内存大小总和
    int64_t biasAndPermutedRowsBytesSum = (alignH * biasIsNeedBuffer + alignH) * inputDataTypeSize_ * DOUBLE_BUFFER_V2 + 
                                           alignH * inputDataTypeSize_;                                    
    // skip1,skip2,out在单行的情况下所占的内存大小总和
    int64_t skip1Skip2OutBytesSumPerRow = (alignH + alignH * skip2IsNeedBuffer + alignH) * 
                                           inputDataTypeSize_;

    int64_t expandedSrcToDstRowSum = AlignParamV2(normalCoreHandleNum_, INT_NUM_OF_BYTES_V2) * k_ * INT_NUM_OF_BYTES_V2;

    if (dataType_ == DataType::BF16) {
        biasAndPermutedRowsBytesSum = (alignH * biasIsNeedBuffer + alignH) * inputDataTypeSize_ * DOUBLE_BUFFER_V2 * 
                                       TRIPLE_BUFFER_V2;
        skip1Skip2OutBytesSumPerRow = (alignH * TRIPLE_BUFFER_V2 + alignH * skip2IsNeedBuffer * 
                                       TRIPLE_BUFFER_V2 + alignH) * inputDataTypeSize_;
    }

    int64_t normalCoreHandleNumPerLoop = (ubSize_ - biasAndPermutedRowsBytesSum - expandedSrcToDstRowSum) / 
            (skip1Skip2OutBytesSumPerRow + alignIntK * INT_NUM_OF_BYTES_V2 + alignK * inputDataTypeSize_);    
    
    if (normalCoreHandleNumPerLoop <= 0) {
        isCanLoadAllBias_ = false;
        return GraphStatus::GRAPH_FAILED;
    }
    // 非尾核，每个核，非尾Loop，每次loop需要处理的skip1行数 (每次loop处理的行数，尽量用满inputUbSize)
    normalCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop, normalCoreHandleNum_);
    // 非尾核，每个核的loop次数
    normalCoreLoopNum_ = (normalCoreHandleNum_ + normalCoreHandleNumPerLoop_ - 1) / normalCoreHandleNumPerLoop_;
    // 非尾核，每个核，尾Loop需要处理的skip1行数
    normalCoreHandleNumTailLoop_ = normalCoreHandleNum_ - (normalCoreLoopNum_ - 1) * normalCoreHandleNumPerLoop_;
    // 尾核，非尾Loop需要处理的skip1行数
    tailCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop_, tailCoreHandleNum_);
    // 尾核，非尾loop需要的循环次数
    tailCoreLoopNum_ = (tailCoreHandleNumPerLoop_ == 0) ? 0 :
        (tailCoreHandleNum_ + tailCoreHandleNumPerLoop_ - 1) / tailCoreHandleNumPerLoop_;
    // 尾核，尾Loop需要处理的skip1行数
    tailCoreHandleNumTailLoop_ = tailCoreHandleNum_ - (tailCoreLoopNum_ - 1) * tailCoreHandleNumPerLoop_;
    normalH_ = h_;
    unnormalH_ = h_;
    isCanLoadAllBias_ = true;
    return GraphStatus::GRAPH_SUCCESS;
}
GraphStatus MoeFinalizeRoutingTilingV2::OptimizedCutH()
{
    //对H切分一半并且按照512字节对齐
    normalH_ = (h_ * inputDataTypeSize_ / TIMES_V2 + ALIGNED_H_V2 - 1) / ALIGNED_H_V2 * ALIGNED_H_V2 / inputDataTypeSize_;
    hSliceNum_ = (h_ + normalH_ - 1) / normalH_ - 1;

    unnormalH_ = h_ - h_ / normalH_ * normalH_;
    unnormalH_ = unnormalH_ == 0 ? normalH_ : unnormalH_;

    int64_t alignIntK = AlignParamV2(k_, INT_NUM_OF_BYTES_V2);
    int64_t alignK = AlignParamV2(k_, inputDataTypeSize_);

    int64_t alignH = normalH_;
    int64_t skip2IsNeedBuffer = (skip2IsNull_ == 1) ? 0 : 1;
    int64_t biasIsNeedBuffer = (biasIsNull_ == 1) ? 0 : 1;

    int64_t biasAndPermutedRowsBytesSum = (alignH * biasIsNeedBuffer + alignH) * inputDataTypeSize_ * 
                                           UNROLL_TIMES_WITH_K2_V2 + alignH * inputDataTypeSize_;

    int64_t skip1Skip2OutBytesSumPerRow = (alignH + alignH * skip2IsNeedBuffer + alignH) * 
                                           inputDataTypeSize_;

    int64_t expandedSrcToDstRowSum = AlignParamV2(normalCoreHandleNum_, INT_NUM_OF_BYTES_V2) * k_ * INT_NUM_OF_BYTES_V2;

    int64_t normalCoreHandleNumPerLoop = (ubSize_ - biasAndPermutedRowsBytesSum - expandedSrcToDstRowSum) /
            (skip1Skip2OutBytesSumPerRow * DOUBLE_BUFFER_V2 + alignIntK * INT_NUM_OF_BYTES_V2 * DOUBLE_BUFFER_V2 + 
            alignK * inputDataTypeSize_ * DOUBLE_BUFFER_V2);

    if (normalCoreHandleNumPerLoop <= 0) {
        isOptimizedCutH_ = false;
        return GraphStatus::GRAPH_FAILED;
    }
  
    normalCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop , normalCoreHandleNum_);
    normalCoreLoopNum_ = (normalCoreHandleNum_ + normalCoreHandleNumPerLoop_ - 1) / normalCoreHandleNumPerLoop_;

    normalCoreHandleNumTailLoop_ = normalCoreHandleNum_ - (normalCoreLoopNum_ - 1) * normalCoreHandleNumPerLoop_;

    tailCoreHandleNumPerLoop_ = min(normalCoreHandleNumPerLoop_, tailCoreHandleNum_);
    tailCoreLoopNum_ = (tailCoreHandleNumPerLoop_ == 0) ? 0 :
                       (tailCoreHandleNum_ + tailCoreHandleNumPerLoop_ - 1) / tailCoreHandleNumPerLoop_;
    tailCoreHandleNumTailLoop_ = tailCoreHandleNum_ - (tailCoreLoopNum_ - 1) * tailCoreHandleNumPerLoop_; 

    isOptimizedCutH_ = true; 
    return GraphStatus::GRAPH_SUCCESS;
}
GraphStatus MoeFinalizeRoutingTilingV2::CalcTilingData()
{
    // 非尾核，每个核处理的skip1行数
    normalCoreHandleNum_ = (totalRowNum_ + totalCoreNum_ - 1) / totalCoreNum_;
    // 使用的核数
    usedCoreNum_ = min((totalRowNum_ + normalCoreHandleNum_ - 1) / normalCoreHandleNum_, totalCoreNum_);
    // 尾核, 需要处理的skip1行数
    tailCoreHandleNum_ = totalRowNum_ - (usedCoreNum_ - 1) * normalCoreHandleNum_;
    if ((h_ == NETWORKSIZE2_V2) && (dataType_ == DataType::FLOAT)
         && (skip1IsNull_ == 0) && (biasIsNull_ == 0)
         && (k_ % TIMES_V2 == 0) && (dropPadMode_ == 0)) {
        if (OptimizedCutH() == GraphStatus::GRAPH_SUCCESS) {
            return GraphStatus::GRAPH_SUCCESS;
        }
    }

    if (LoadBiasAndCalcTiling() == GraphStatus::GRAPH_SUCCESS) {
        return GraphStatus::GRAPH_SUCCESS;
    }
    // 开启double buffer并全载H和K，计算tilingData
    if (LoadHKAndCalcTiling() == GraphStatus::GRAPH_SUCCESS) {
        return GraphStatus::GRAPH_SUCCESS;
    }

//    OPS_LOG_I("Tiling4MoeFinalizeRouting", "CalcTilingData load all h_ fialed, will cut h_.");
    // 切分H并计算tilingData
    isCanLoadH_ = false;
    CutH();
    return GraphStatus::GRAPH_SUCCESS;
}
int64_t MoeFinalizeRoutingTilingV2::GetAllBiasTilingKey() const
{
        if (dataType_ == DataType::FLOAT) {
            if (biasIsNull_ == 1) {
                return DTYPE_FLOAT_DB_ALL_BIAS_V2_WITHOUT_BIAS;
            }
            return DTYPE_FLOAT_DB_ALL_BIAS_V2;
        }
        if (dataType_ == DataType::FLOAT16) {
            if (biasIsNull_ == 1) {
                return DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS;
            }
            return DTYPE_FLOAT16_DB_ALL_BIAS_V2;
        }
        if (biasIsNull_ == 1) {
            return DTYPE_BF16_ALL_BIAS_V2_WITHOUT_BIAS;
        }
        return DTYPE_BF16_ALL_BIAS_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKeyForBigK() const
{
    if (dataType_ == DataType::FLOAT) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_BIG_K_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_BIG_K_V2;
    }
    if (dataType_ == DataType::FLOAT16) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT16_BIG_K_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT16_BIG_K_V2;
    }
    if (biasIsNull_ == 1) {
        return DTYPE_BF16_BIG_K_V2_WITHOUT_BIAS;
    }
    return DTYPE_BF16_BIG_K_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKeyForLoadH() const
{
    if (dataType_ == DataType::FLOAT) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_DB_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_DB_V2;
    }
    if (dataType_ == DataType::FLOAT16) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT16_DB_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT16_DB_V2;
    }
    if (biasIsNull_ == 1) {
        return DTYPE_BF16_V2_WITHOUT_BIAS;
    }
    return DTYPE_BF16_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKeyForK2() const
{
    if (dataType_ == DataType::FLOAT) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_CUTH_K2_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_CUTH_K2_V2;
    }
    if (dataType_ == DataType::FLOAT16) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT16_CUTH_K2_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT16_CUTH_K2_V2;
    }
    if (biasIsNull_ == 1) {
        return DTYPE_BF16_CUTH_K2_V2_WITHOUT_BIAS;
    }
    return DTYPE_BF16_CUTH_K2_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKeyForK4() const
{
    if (dataType_ == DataType::FLOAT) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_CUTH_K4_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_CUTH_K4_V2;
    }
    if (dataType_ == DataType::FLOAT16) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT16_CUTH_K4_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT16_CUTH_K4_V2;
    }
    if (biasIsNull_ == 1) {
        return DTYPE_BF16_CUTH_K4_V2_WITHOUT_BIAS;
    }
    return DTYPE_BF16_CUTH_K4_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKeyForDefault() const
{
    if (dataType_ == DataType::FLOAT) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_CUTH_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_CUTH_V2;
    }
    if (dataType_ == DataType::FLOAT16) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT16_CUTH_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT16_CUTH_V2;
    }
    if (biasIsNull_ == 1) {
        return DTYPE_BF16_CUTH_V2_WITHOUT_BIAS;
    }
    return DTYPE_BF16_CUTH_V2;
}
int64_t MoeFinalizeRoutingTilingV2::GetTilingKey() const
{
    if (isOptimizedCutH_) {
        if (biasIsNull_ == 1) {
            return DTYPE_FLOAT_CUTH_NETWORK_V2_WITHOUT_BIAS;
        }
        return DTYPE_FLOAT_CUTH_NETWORK_V2;
    }
    if (isCanLoadAllBias_) {
        return GetAllBiasTilingKey();
    }
    if (k_ > BOUND_K_V2) {
        return GetTilingKeyForBigK();
    }
    if (isCanLoadH_) {
        return GetTilingKeyForLoadH();
    }
    if (k_ == UNROLL_TIMES_WITH_K2_V2) {
        return GetTilingKeyForK2();
    } else if (k_ == UNROLL_TIMES_WITH_K4_V2) {
        return GetTilingKeyForK4();
    }
    
    return GetTilingKeyForDefault();
}

//inline static GraphStatus MoeFinalizeRoutingSetTilingData(gert::TilingContext* context,
//                                                              MoeFinalizeRoutingV2TilingData& tilingData)
//{
//    if (tilingData.GetDataSize() > context->GetRawTilingData()->GetCapacity()) {
//        return GraphStatus::GRAPH_FAILED;
//    }
//    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
//    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
//    return GraphStatus::GRAPH_SUCCESS;
//}


GraphStatus Tiling4MoeFinalizeRoutingV2(MoeFinalizeRoutingV2InputShapes inputs,
                                        MoeFinalizeRoutingV2TilingData &tilingData,
                                        int64_t tileNums, int64_t ubSize, DataType dataType)
{
//    OPS_LOG_D(context->GetNodeName(), "[MoeFinalizeRouting] Tiling4MoeFinalizeRouting running begin");
    MoeFinalizeRoutingTilingV2 tilingOp;
    if (tilingOp.Init(inputs, tileNums, ubSize, dataType) != GraphStatus::GRAPH_SUCCESS) {
        printf("MoeFinalizeRoutingTilingV2 init fail.");
        return GraphStatus::GRAPH_FAILED;
    }

    if (tilingOp.CalcTilingData() != GraphStatus::GRAPH_SUCCESS) {
        printf("MoeFinalizeRoutingTilingV2 calc tilingData fail.");
        return GraphStatus::GRAPH_FAILED;
    }

    tilingOp.GetTilingData(tilingData);
//    if (MoeFinalizeRoutingSetTilingData(context, tilingData) != GraphStatus::GRAPH_SUCCESS) {
//        printf("MoeFinalizeRoutingSetTilingData set tiling data fail.");
//        return GraphStatus::GRAPH_FAILED;
//    }
//    context->SetBlockDim(tilingData.usedCoreNum());
    tilingData.tilingKey = tilingOp.GetTilingKey();
//    size_t* workspaces = context->GetWorkspaceSizes(1);
//    OPS_ERR_IF(workspaces == nullptr,
//        OPS_LOG_E(context->GetNodeName(), "workspaces is nullptr."),
//        return GraphStatus::GRAPH_FAILED);
    tilingData.workSpaceSize = WORKSPACE_SIZE_V2;

    return GraphStatus::GRAPH_SUCCESS;
}

//GraphStatus TilingPrepareForMoeFinalizeRoutingV2(gert::TilingParseContext* context)
//{
//  return GraphStatus::GRAPH_SUCCESS;
//}
//
//IMPL_OP_OPTILING(MoeFinalizeRoutingV2)
//.Tiling(Tiling4MoeFinalizeRoutingV2)
//.TilingParse<MoeFinalizeRoutingCompileInfoV2>(TilingPrepareForMoeFinalizeRoutingV2);

}  // namespace TileOps
