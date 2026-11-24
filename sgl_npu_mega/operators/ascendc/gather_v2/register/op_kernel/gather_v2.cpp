/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file gather_v2.cpp
 * \brief
 */

#include "pk_kernel_args.h"
#include "gather_v2_simd.h"

using namespace AscendC;
using namespace gatherv2;

extern "C" __attribute__((noinline)) __aicore__ void gather_v2_impl_v2(__gm__ const uint64_t *packedArgs,
    const pk_runtime::NativeSystemArgs *sysArgs) {
    auto *ios = (__gm__ uint8_t *)packedArgs;
    auto *args = pk_runtime::OperatorTiling(sysArgs);
    const uint16_t tId = sysArgs->blockIdx;
    const uint16_t tCnt = sysArgs->blockDim;

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t *x = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *indices = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *y = (__gm__ uint8_t*)(ios_ptr[2]);
    
    GM_ADDR x_gm = x;
    GM_ADDR indices_gm = indices;
    GM_ADDR y_gm = y;

    __gm__ TileOps::GatherV2TilingData *args_ptr2 = (__gm__ TileOps::GatherV2TilingData*)args;
    TileOps::GatherV2TilingData tiling;

    tiling.needCoreNum = args_ptr2->needCoreNum;
    tiling.batchSize = args_ptr2->batchSize;
    tiling.outerSize = args_ptr2->outerSize;
    tiling.gatherDimSize = args_ptr2->gatherDimSize;
    tiling.gatherSize = args_ptr2->gatherSize;
    tiling.innerSize = args_ptr2->innerSize;
    tiling.xSize = args_ptr2->xSize;
    tiling.indicesSize = args_ptr2->indicesSize;
    tiling.ySize = args_ptr2->ySize;
    tiling.negativeIndexSupport = args_ptr2->negativeIndexSupport;
    tiling.perCoreElements = args_ptr2->perCoreElements;
    tiling.lastCoreElements = args_ptr2->lastCoreElements;
    tiling.maxElement = args_ptr2->maxElement;
    tiling.indiceUbSize = args_ptr2->indiceUbSize;
    tiling.dtypeSize = args_ptr2->dtypeSize;
    tiling.supportOutOfBoundIndex = args_ptr2->supportOutOfBoundIndex;
    tiling.indicesDtypeSize = args_ptr2->indicesDtypeSize; 

    if (tiling.indicesDtypeSize == 8) {
        Gatherv2Simd<int64_t> gatherv2Op;
        gatherv2Op.Init(x_gm, indices_gm, nullptr, y_gm, &tiling);
        pk_runtime::OperatorWait(sysArgs);
        gatherv2Op.Process(tId, tCnt);
    } else {
        Gatherv2Simd<int32_t> gatherv2Op;
        gatherv2Op.Init(x_gm, indices_gm, nullptr, y_gm, &tiling);
        pk_runtime::OperatorWait(sysArgs);
        gatherv2Op.Process(tId, tCnt);
    }
}

extern "C" __global__ __aicore__ void gather_v2(){
    const pk_runtime::OperatorCall invocation(nullptr, 0, 0);
    gather_v2_impl_v2((__gm__ const uint64_t *)nullptr, &invocation.system);
}