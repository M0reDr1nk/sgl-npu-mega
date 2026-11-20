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
 * \file moe_compute_expert_tokens_tiling.cc
 * \brief
 */
#include <cmath>
#include <stdio.h>
#include "moe_compute_expert_tokens_tiling.h"

using namespace std;
//using namespace ge;
//using namespace AscendC;

namespace TileOps {

static const size_t SHAPE_SIZE = 1;
static const int64_t ONCE_HANDLE_COUNT = 320;
static const int64_t ONCE_RPG_MAX_COUNT = 255;
static const int64_t SYS_WORKSPACE = 16 * 1024 * 1024;

static const int64_t E_BOUND_NUM = 256;
static const int64_t BSK_BOUND_NUM = 12000;
static const int64_t NET_E_BOUND_NUM = 8;
static const int64_t NET_BSK_BOUND_NUM = 65536;
static const int64_t EXTRA_WORKSAPCE = 32;
static const int64_t E_BOUND_NUM_UP_LIMIT = 2048;
static const int64_t BSK_BOUND_NUM_UP_LIMIT = std::pow(2, 24);

inline static int64_t CeilDiv(int64_t value, int64_t factor)
{
    int64_t valueNum = 0;
    if (factor == 0) {
        return value;
    }
    if (value % factor == 0) {
        valueNum = value / factor;
    } else {
        valueNum = value / factor + 1;
    }
    return valueNum;
}

inline static int64_t RoundUp(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

inline static int64_t CalcWorkLocal(int64_t handleNum)
{
    int64_t elementsPerBlock = 32 / sizeof(float);
    int64_t elementsPerRepeat = 256 / sizeof(float);

    int64_t firstMaxRepeat = RoundUp(handleNum, elementsPerRepeat);
    int64_t iter1OutputCount = firstMaxRepeat * 2;
    int64_t iter2AlignStart = RoundUp(iter1OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t iter2OutputCount = RoundUp(iter1OutputCount, elementsPerRepeat) * 2;
    int64_t iter3AlignStart = RoundUp(iter2OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t iter3OutputCount = RoundUp(iter2OutputCount, elementsPerRepeat) * 2;

    int64_t iter3AlignEnd = RoundUp(iter3OutputCount, elementsPerBlock) * elementsPerBlock;
    int64_t finalWorkLocalNeedSize = iter2AlignStart + iter3AlignStart + iter3AlignEnd;
    return finalWorkLocalNeedSize;
}

static inline uint32_t CalcNumOfExpertTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcNumOfExpertTiling.");
    
    int64_t normalCoreHandleNumAfter = (tilingData.numOfExpert + tilingData.totalCoreNum - 1) / tilingData.totalCoreNum;
    int64_t usedCoreNumAfter = min(RoundUp(tilingData.numOfExpert, normalCoreHandleNumAfter), tilingData.totalCoreNum);
    int64_t tailCoreHandleNumAfter = tilingData.numOfExpert - (usedCoreNumAfter - 1) * normalCoreHandleNumAfter;

    int64_t normalCoreHandleNumPerLoopAfter = (normalCoreHandleNumAfter > ONCE_RPG_MAX_COUNT) ? ONCE_RPG_MAX_COUNT : normalCoreHandleNumAfter;
    int64_t normalCoreLoopNumAfter =  CeilDiv(normalCoreHandleNumAfter, normalCoreHandleNumPerLoopAfter);
    int64_t normalCoreHandleNumTailLoopAfter = normalCoreHandleNumAfter - (normalCoreLoopNumAfter - 1) * normalCoreHandleNumPerLoopAfter;

    int64_t tailCoreHandleNumPerLoopAfter = (tailCoreHandleNumAfter > ONCE_RPG_MAX_COUNT) ? ONCE_RPG_MAX_COUNT : tailCoreHandleNumAfter;
    int64_t tailCoreLoopNumAfter =  CeilDiv(tailCoreHandleNumAfter, tailCoreHandleNumPerLoopAfter);
    int64_t tailCoreHandleNumTailLoopAfter = tailCoreHandleNumAfter  - (tailCoreLoopNumAfter - 1) * tailCoreHandleNumPerLoopAfter;

    tilingData.normalCoreHandleNumAfter = (normalCoreHandleNumAfter);
    tilingData.normalCoreLoopNumAfter = (normalCoreLoopNumAfter);
    tilingData.normalCoreHandleNumPerLoopAfter = (normalCoreHandleNumPerLoopAfter);
    tilingData.normalCoreHandleNumTailLoopAfter = (normalCoreHandleNumTailLoopAfter);

    tilingData.tailCoreHandleNumAfter = (tailCoreHandleNumAfter);
    tilingData.tailCoreLoopNumAfter = (tailCoreLoopNumAfter);
    tilingData.tailCoreHandleNumPerLoopAfter = (tailCoreHandleNumPerLoopAfter);
    tilingData.tailCoreHandleNumTailLoopAfter = (tailCoreHandleNumTailLoopAfter);
    tilingData.usedCoreNumAfter = (usedCoreNumAfter);

    return 0;
}

static inline uint32_t CalcSortedExpertTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcSortedExpertTiling.");

    int64_t normalCoreHandleNumBefore = (tilingData.sortedExpertNum + tilingData.totalCoreNum - 1) / tilingData.totalCoreNum;
    int64_t usedCoreNumBefore = min(RoundUp(tilingData.sortedExpertNum, normalCoreHandleNumBefore), tilingData.totalCoreNum);
    int64_t tailCoreHandleNumBefore = tilingData.sortedExpertNum - (usedCoreNumBefore - 1) * normalCoreHandleNumBefore;

    int64_t normalCoreHandleNumPerLoopBefore = (normalCoreHandleNumBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : normalCoreHandleNumBefore;
    int64_t normalCoreLoopNumBefore =  CeilDiv(normalCoreHandleNumBefore, normalCoreHandleNumPerLoopBefore);
    int64_t normalCoreHandleNumTailLoopBefore = normalCoreHandleNumBefore - (normalCoreLoopNumBefore - 1) * normalCoreHandleNumPerLoopBefore;

    int64_t tailCoreHandleNumPerLoopBefore = (tailCoreHandleNumBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : tailCoreHandleNumBefore;
    int64_t tailCoreLoopNumBefore =  CeilDiv(tailCoreHandleNumBefore, tailCoreHandleNumPerLoopBefore);
    int64_t tailCoreHandleNumTailLoopBefore = tailCoreHandleNumBefore  - (tailCoreLoopNumBefore - 1) * tailCoreHandleNumPerLoopBefore;

    tilingData.normalCoreHandleNumBefore = (normalCoreHandleNumBefore);
    tilingData.normalCoreLoopNumBefore = (normalCoreLoopNumBefore);
    tilingData.normalCoreHandleNumPerLoopBefore = (normalCoreHandleNumPerLoopBefore);
    tilingData.normalCoreHandleNumTailLoopBefore = (normalCoreHandleNumTailLoopBefore);

    tilingData.tailCoreHandleNumBefore = (tailCoreHandleNumBefore);
    tilingData.tailCoreLoopNumBefore = (tailCoreLoopNumBefore);
    tilingData.tailCoreHandleNumPerLoopBefore = (tailCoreHandleNumPerLoopBefore);
    tilingData.tailCoreHandleNumTailLoopBefore = (tailCoreHandleNumTailLoopBefore);
    tilingData.usedCoreNumBefore = (usedCoreNumBefore);

    return 0;
}

static inline uint32_t CalcTemplate3ParamTiling(MoeComputeExpertTokensTilingData& tilingData)
{
//    OPS_LOG_D(context->GetNodeName(), "TilingComputeExpertTokens Enter CalcTemplate3ParamTiling.");

    int64_t handleNumPerCoreBefore = CeilDiv(CeilDiv(tilingData.sortedExpertNum, tilingData.totalCoreNum), ONCE_HANDLE_COUNT) * ONCE_HANDLE_COUNT;
    int64_t loopCountBefore = CeilDiv(handleNumPerCoreBefore, ONCE_HANDLE_COUNT);
    int64_t handleNumPerLoopBefore = ONCE_HANDLE_COUNT; 
    int64_t usedCoreNumBefore3 = min(RoundUp(tilingData.sortedExpertNum, handleNumPerCoreBefore), tilingData.totalCoreNum);
    int64_t handleNumTailCoreBefore = tilingData.sortedExpertNum - (usedCoreNumBefore3 - 1) * handleNumPerCoreBefore;
    int64_t loopCountTailBefore = 1;
    int64_t handleNumTailCorePerLoopBefore = handleNumTailCoreBefore;
    
    int64_t handleNumTailCoreMainLoop = (handleNumTailCoreBefore > ONCE_HANDLE_COUNT) ? ONCE_HANDLE_COUNT : handleNumTailCoreBefore;
    int64_t loopCountTailCoreMainLoop = (handleNumTailCoreBefore > ONCE_HANDLE_COUNT)? handleNumTailCoreBefore / ONCE_HANDLE_COUNT: 1;
    int64_t handleNumTailCoreTailLoop = handleNumTailCoreBefore - loopCountTailCoreMainLoop * handleNumTailCoreMainLoop;
    int64_t loopCountTailCoreTailLoop = handleNumTailCoreTailLoop == 0 ? 0: 1;
    int64_t handleExpertNumMainCorePerLoop = (tilingData.numOfExpert >= E_BOUND_NUM) ? E_BOUND_NUM : tilingData.numOfExpert;
    int64_t handleExpertNumLoopCount = CeilDiv(tilingData.numOfExpert, E_BOUND_NUM);
    int64_t handleExpertNumTailCorePerLoop = tilingData.numOfExpert - (handleExpertNumLoopCount - 1) * handleExpertNumMainCorePerLoop;

    tilingData.handleNumPerCoreBefore = (handleNumPerCoreBefore);
    tilingData.handleNumTailCoreBefore = (handleNumTailCoreBefore);
    tilingData.loopCountBefore = (loopCountBefore);
    tilingData.loopCountTailBefore = (loopCountTailBefore);
    tilingData.handleNumPerLoopBefore = (handleNumPerLoopBefore);
    tilingData.handleNumTailCorePerLoopBefore = (handleNumTailCorePerLoopBefore);

    tilingData.handleNumTailCoreMainLoop = (handleNumTailCoreMainLoop);
    tilingData.loopCountTailCoreMainLoop = (loopCountTailCoreMainLoop);
    tilingData.handleNumTailCoreTailLoop = (handleNumTailCoreTailLoop);
    tilingData.loopCountTailCoreTailLoop = (loopCountTailCoreTailLoop);
    tilingData.handleExpertNumMainCorePerLoop = (handleExpertNumMainCorePerLoop);
    tilingData.handleExpertNumLoopCount = (handleExpertNumLoopCount);
    tilingData.handleExpertNumTailCorePerLoop = (handleExpertNumTailCorePerLoop);
    tilingData.usedCoreNumBefore3 = (usedCoreNumBefore3);

    return 0;
}

uint32_t Tiling4MoeComputeExpertTokens(std::vector<int64_t> inShape,
                                       int32_t numOfExpert,
                                       MoeComputeExpertTokensTilingData &tilingData,
                                       uint32_t tileCount)
{
    const int64_t totalCoreNum = tileCount;

    // 设置totalCoreNum
    tilingData.totalCoreNum = totalCoreNum;

    // 设置总ubsize
    int64_t ubSize = 192 * 1024;;
    tilingData.ubSize = (ubSize);

    // 获取sortedExpert的维度
    auto sortedExpertInputShape = inShape;

    tilingData.sortedExpertNum = (sortedExpertInputShape[0]);

    tilingData.numOfExpert = (numOfExpert);

    // 设置syncAll之前before模板3的参数
    if(CalcTemplate3ParamTiling(tilingData) != 0) {
        return 1;
    }

    // 设置syncAll之前的参数设置
    if(CalcSortedExpertTiling(tilingData) != 0) {
        return 1;
    }

    // 设置syncAll之后的参数设置
    if(CalcNumOfExpertTiling(tilingData) != 0) {
        return 1;
    }

    // 设置tilingKey
    bool isSortedExpertOverBound = (tilingData.sortedExpertNum > BSK_BOUND_NUM);
    bool isNumOfExpertOverBound = (tilingData.numOfExpert > E_BOUND_NUM);
    if (!isSortedExpertOverBound && !isNumOfExpertOverBound) {
        tilingData.tilingKey = (COM_SCENE_FLAG_1);
    } else if (isSortedExpertOverBound && !isNumOfExpertOverBound) {
        tilingData.tilingKey = (COM_SCENE_FLAG_2);
    } else {
        tilingData.tilingKey = (COM_SCENE_FLAG_3);
    }

    // 特殊网络case场景
    bool isNetScene = (tilingData.sortedExpertNum == NET_BSK_BOUND_NUM) &&
                      (tilingData.numOfExpert == NET_E_BOUND_NUM);
    if (isNetScene) {
        tilingData.tilingKey = (COM_SCENE_FLAG_1);
    }

     // 计算workLocal使用空间
    int64_t handleNum = tilingData.normalCoreHandleNumBefore;
    int64_t workLocalNeedSize = CalcWorkLocal(handleNum);
    tilingData.workLocalNeedSize = (workLocalNeedSize);

    // 设置workspace
    size_t userSize = tilingData.numOfExpert * tilingData.totalCoreNum * sizeof(int32_t);
    size_t sysWorkspaceSize = SYS_WORKSPACE;
    tilingData.userWorkspaceSize = userSize + sysWorkspaceSize;

    return 0;
}

}  // namespace TileOps
