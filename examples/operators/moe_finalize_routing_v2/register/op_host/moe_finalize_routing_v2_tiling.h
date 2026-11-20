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
 * \file moe_finalize_routing_v2_tiling.h
 * \brief
 */

#ifndef TILE_OPS_MOE_FINALIZE_ROUTING_V2_TILING_H
#define TILE_OPS_MOE_FINALIZE_ROUTING_V2_TILING_H

#include <cstdint>
#include <limits>
#include <vector>
#include <cstddef>

//#include "register/tilingdata_base.h"
//#include "register/op_impl_registry.h"
//#include "tiling/tiling_api.h"

namespace TileOps {

using StorageShape = std::vector<int64_t>;

enum class GraphStatus {
    GRAPH_SUCCESS = 0,
    GRAPH_FAILED = -1,
};

// 这边都是shape
struct MoeFinalizeRoutingV2InputShapes{
    std::vector<int> expandedXShape;  // Input, MoeF的FN输出，2D tensor; 数据类型是 FLOAT16、BFLOAT16、FLOAT32
    std::vector<int> expandedRowIdxShape;  // Input, 1D tensor
    std::vector<int> x1OptionalShape;  // Input, 2D tensor
    std::vector<int> x2OptionalShape;  // Input, 2D tensor
    std::vector<int> biasOptionalShape;  // Input, 2D tensor
    std::vector<int> scalesOptionalShape;  // Input, 2D tensor
    std::vector<int> expertIdxOptionalShape;  // Input, 2D tensor
    std::vector<int> outShape; // Output, out, 2D tensor
    std::vector<int> workspaceSizeShape;  // Output, 需要在Device侧申请的workspace大小
    int64_t dropPadModeOptional;  //  Input, int64数据类型，表示是否支持丢弃模式，取值范围为0，默认值为0
};

enum class DataType : int {
    INT32 = 1,
    BF16 = 2,
    FLOAT = 3,
    FLOAT16 = 4,
};

const int64_t DTYPE_FLOAT_BIG_K_V2 = 20000;
const int64_t DTYPE_FLOAT16_BIG_K_V2 = 20001;
const int64_t DTYPE_BF16_BIG_K_V2 = 20002;
const int64_t DTYPE_BF16_V2 = 20003;
const int64_t DTYPE_FLOAT_DB_V2 = 20004;
const int64_t DTYPE_FLOAT16_DB_V2 = 20005;
const int64_t DTYPE_FLOAT_CUTH_K2_V2 = 20006;
const int64_t DTYPE_FLOAT16_CUTH_K2_V2 = 20007;
const int64_t DTYPE_BF16_CUTH_K2_V2 = 20008;
const int64_t DTYPE_FLOAT_CUTH_K4_V2 = 20009;
const int64_t DTYPE_FLOAT16_CUTH_K4_V2 = 20010;
const int64_t DTYPE_BF16_CUTH_K4_V2 = 20011;
const int64_t DTYPE_FLOAT_CUTH_V2 = 20012;
const int64_t DTYPE_FLOAT16_CUTH_V2 = 20013;
const int64_t DTYPE_BF16_CUTH_V2 = 20014;
const int64_t DTYPE_FLOAT_DB_ALL_BIAS_V2 = 20015;
const int64_t DTYPE_FLOAT16_DB_ALL_BIAS_V2 = 20016;
const int64_t DTYPE_BF16_ALL_BIAS_V2 = 20017;
const int64_t DTYPE_FLOAT_CUTH_NETWORK_V2 = 20018;
const int64_t DTYPE_FLOAT_BIG_K_V2_WITHOUT_BIAS = 20019;
const int64_t DTYPE_FLOAT16_BIG_K_V2_WITHOUT_BIAS = 20020;
const int64_t DTYPE_BF16_BIG_K_V2_WITHOUT_BIAS = 20021;
const int64_t DTYPE_BF16_V2_WITHOUT_BIAS = 20022;
const int64_t DTYPE_FLOAT_DB_V2_WITHOUT_BIAS = 20023;
const int64_t DTYPE_FLOAT16_DB_V2_WITHOUT_BIAS = 20024;
const int64_t DTYPE_FLOAT_CUTH_K2_V2_WITHOUT_BIAS = 20025;
const int64_t DTYPE_FLOAT16_CUTH_K2_V2_WITHOUT_BIAS = 20026;
const int64_t DTYPE_BF16_CUTH_K2_V2_WITHOUT_BIAS = 20027;
const int64_t DTYPE_FLOAT_CUTH_K4_V2_WITHOUT_BIAS = 20028;
const int64_t DTYPE_FLOAT16_CUTH_K4_V2_WITHOUT_BIAS = 20029;
const int64_t DTYPE_BF16_CUTH_K4_V2_WITHOUT_BIAS = 20030;
const int64_t DTYPE_FLOAT_CUTH_V2_WITHOUT_BIAS = 20031;
const int64_t DTYPE_FLOAT16_CUTH_V2_WITHOUT_BIAS = 20032;
const int64_t DTYPE_BF16_CUTH_V2_WITHOUT_BIAS = 20033;
const int64_t DTYPE_FLOAT_DB_ALL_BIAS_V2_WITHOUT_BIAS = 20034;
const int64_t DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS = 20035;
const int64_t DTYPE_BF16_ALL_BIAS_V2_WITHOUT_BIAS = 20036;
const int64_t DTYPE_FLOAT_CUTH_NETWORK_V2_WITHOUT_BIAS = 20037;

struct MoeFinalizeRoutingV2TilingData {
    int64_t totalCoreNum;
    int64_t usedCoreNum;
    int64_t skip2IsNull;
    int64_t biasRowNum;                   // bias的行数
    int64_t totalRowNum;                  // skip1的行数
    int64_t H;                            // skip1的列数
    int64_t normalH;                      // skip1的列数切分后满载的列数大小
    int64_t unnormalH;                    // skip1的列数切分后满载后剩余的列数大小
    int64_t hSliceNum;                    // skip1的列数切分的次数
    int64_t normalK;                      // scales的列数切分后满载的列数大小
    int64_t unnormalK;                    // scales的列数切分后满载后剩余的列数大小
    int64_t kSliceNum;                    // scales的列数切片的数量
    int64_t K;                            // scales的列数
    int64_t normalCoreHandleNum;          // 非尾核，每个核处理的skip1行数
    int64_t normalCoreLoopNum;            // 非尾核，每个核需要的循环次数
    int64_t normalCoreHandleNumPerLoop;   // 非尾核，每个核，非尾Loop，每次loop需要处理的skip1行数
    int64_t normalCoreHandleNumTailLoop;  // 非尾核，每个核，尾Loop需要处理的skip1行数
    int64_t tailCoreHandleNum;            // 尾核处理的skip1行数
    int64_t tailCoreLoopNum;              // 尾核，每个核需要的循环次数
    int64_t tailCoreHandleNumPerLoop;     // 尾核，每个核，非尾Loop需要处理的skip1行数
    int64_t tailCoreHandleNumTailLoop;    // 尾核，每个核，尾Loop需要处理的skip1行数
    int64_t tilingKey;
    int64_t skip1IsNull;
    int64_t dropPadMode;
    int64_t scalesIsNull;
    int64_t workSpaceSize;
    // Decode optimization for the generic BF16 CutH kernel.  When enabled,
    // tiles are distributed over the flattened (token, H-slice) space
    // instead of assigning all H slices of a token to one core.
    int64_t nHParallelMode;
    // DataType enum value for scales.  The activation/output dtype and routing
    // weight dtype are independent (GLM uses BF16 activations + FP32 scales).
    int64_t scalesDataType;
    int64_t roundRoutedBeforeSkip = 0;
};

// REGISTER_TILING_DATA_CLASS(MoeFinalizeRoutingV2, MoeFinalizeRoutingV2TilingData)

struct MoeFinalizeRoutingCompileInfoV2 {
    int32_t totalCoreNum = 0;
    uint64_t ubSize = 0;
};
struct ShapeParamsV2 {
    const StorageShape *expandedXShape = nullptr;
    const StorageShape *expandedRowIdxShape = nullptr;
    const StorageShape *x1Shape = nullptr;
    const StorageShape *x2Shape = nullptr;
    const StorageShape *biasShape = nullptr;
    const StorageShape *scalesShape = nullptr;
};

class MoeFinalizeRoutingTilingV2 {
public:
    GraphStatus Init(MoeFinalizeRoutingV2InputShapes inputs, int64_t tileNums, int64_t ubSize, DataType dataType);
    GraphStatus CalcTilingData();
    void GetTilingData(MoeFinalizeRoutingV2TilingData& tilingData) const;
    int64_t GetTilingKey() const;
protected:
    GraphStatus CheckParamsShape(MoeFinalizeRoutingV2InputShapes inputShapes);
    GraphStatus SetPlatformInfo(int64_t tileNums, int64_t ubSize);
    GraphStatus SetParamInfo(MoeFinalizeRoutingV2InputShapes inputs, DataType dataType);
    GraphStatus LoadHKAndCalcTiling();
    GraphStatus LoadBiasAndCalcTiling();
    GraphStatus OptimizedCutH();
    void CutH();
    int64_t GetAllBiasTilingKey() const;
    int64_t GetTilingKeyForBigK() const;
    int64_t GetTilingKeyForLoadH() const;
    int64_t GetTilingKeyForK2() const;
    int64_t GetTilingKeyForK4() const;
    int64_t GetTilingKeyForDefault() const;
private:
    // gert::TilingContext* context_;
    size_t offset_{0};
    int64_t totalCoreNum_{0};
    int64_t ubSize_{0};
    int64_t usedCoreNum_{0};
    int64_t skip2IsNull_{0};
    int64_t biasRowNum_{0};
    int64_t totalRowNum_{0};
    int64_t h_{0};
    int64_t normalH_{0};
    int64_t unnormalH_{0};
    int64_t hSliceNum_{0};
    int64_t normalK_{0};
    int64_t unnormalK_{0};
    int64_t kSliceNum_{0};
    int64_t k_{0};
    int64_t normalCoreHandleNum_{0};
    int64_t normalCoreLoopNum_{0};
    int64_t normalCoreHandleNumPerLoop_{0};
    int64_t normalCoreHandleNumTailLoop_{0};
    int64_t tailCoreHandleNum_{0};
    int64_t tailCoreLoopNum_{0};
    int64_t tailCoreHandleNumPerLoop_{0};
    int64_t tailCoreHandleNumTailLoop_{0};
    DataType dataType_;
    int inputDataTypeSize_{0};
    int64_t skip1IsNull_{0};
    int64_t biasIsNull_{0};
    bool isCanLoadH_{true};
    bool isCanLoadAllBias_{false};
    bool isOptimizedCutH_{false};
    int64_t scalesIsNull_{0};
    int64_t dropPadMode_{0};
    int64_t nHParallelMode_{0};
};
GraphStatus Tiling4MoeFinalizeRoutingV2(MoeFinalizeRoutingV2InputShapes inputs,
                                        MoeFinalizeRoutingV2TilingData &tilingData,
                                        int64_t tileNums, int64_t ubSize, DataType dataType);
}  // namespace TileOps
#endif
