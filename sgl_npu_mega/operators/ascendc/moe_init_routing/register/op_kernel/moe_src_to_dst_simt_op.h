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

/* !
 * \file moe_src_to_dst_simt_op.h
 * \brief
 */
#ifndef MOE_SRC_TO_DST_SIMT_H
#define MOE_SRC_TO_DST_SIMT_H

#include "moe_common.h"

#define THREAD_NUM 2048

namespace MoeInitRouting {
using namespace AscendC;

class MoeSrcToDstSimtOp {
public:
    __aicore__ inline MoeSrcToDstSimtOp(){};
    __aicore__ inline void Init(GM_ADDR expandedRowIdx, GM_ADDR expandDstToSrcRow,
        const MoeInitRoutingTilingData *tilingData, uint16_t tileId, uint16_t numTiles);
    __aicore__ inline void Process();

private:
    __gm__ int32_t *expandDstToSrcRowGm_;
    __gm__ int32_t *expandedRowIdxGm_;

    const GatherOutComputeTilingData *srcToDstTilingData_;

    int64_t blockIdx_;
    int64_t totalLength_;
    int64_t perCoreRows_;
    int64_t coreRows_;
    int32_t threadNum_;
};

__aicore__ inline void MoeSrcToDstSimtOp::Init(GM_ADDR expandedRowIdx, GM_ADDR expandDstToSrcRow,
    const MoeInitRoutingTilingData *tilingData, uint16_t tileId, uint16_t numTiles)
{
    int64_t blockNum_ = threadNum_;
    this->blockIdx_ = tileId;

    this->totalLength_ = tilingData->n * tilingData->k;
    this->srcToDstTilingData_ = &(tilingData->srcToDstComputeParamsOp);
    this->perCoreRows_ = this->srcToDstTilingData_->perCoreRows;
    if (this->blockIdx_ == this->srcToDstTilingData_->needCoreNum - 1) {
        this->coreRows_ = this->srcToDstTilingData_->lastCoreRows;
    } else {
        this->coreRows_ = this->srcToDstTilingData_->perCoreRows;
    }
    this->threadNum_ = THREAD_NUM < this->coreRows_ ? THREAD_NUM : this->coreRows_;

    expandedRowIdxGm_ = (__gm__ int32_t *)expandedRowIdx;
    expandDstToSrcRowGm_ = (__gm__ int32_t *)expandDstToSrcRow;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ComputeSimt(int64_t coreRows, int64_t startIndex,
    __gm__ int32_t *expandDstToSrcRowGm, __gm__ int32_t *expandedRowIdxGm)
{
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < static_cast<int32_t>(coreRows);
        index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t srcIndex = index + startIndex;
        int32_t dstIndex = expandDstToSrcRowGm[srcIndex];
        expandedRowIdxGm[dstIndex] = srcIndex;
    }
}

__aicore__ inline void MoeSrcToDstSimtOp::Process()
{
    if (this->blockIdx_ < this->srcToDstTilingData_->needCoreNum) {
        int32_t startIndex = this->blockIdx_ * this->perCoreRows_;
        Simt::VF_CALL<ComputeSimt>(Simt::Dim3{ static_cast<uint32_t>(this->threadNum_), 1, 1 }, this->coreRows_,
            startIndex, expandDstToSrcRowGm_, expandedRowIdxGm_);
    }
}
} // namespace MoeInitRouting
#endif // MOE_SRC_TO_DST_SIMT_H