//
// Created by x00464572 on 2026/3/27.
//

#ifndef MEGAKERNEL_ROPE_TILING_H
#define MEGAKERNEL_ROPE_TILING_H
#include "ge_error_codes.h"

inline ge::graphStatus TilingRopeWithSinCosCache(uint64_t numQHeads, uint64_t numKHeads, uint64_t headSize, uint64_t qStride,
                                   uint64_t kStride, bool isNeoxStyle, std::vector<uint64_t> mRope,
                                   std::vector<uint64_t> qOutShape, std::vector<uint64_t> cosSinCacheShape,
                                   uint64_t dataType, const uint32_t tileCount,
                                   RopeWithSinCosCacheTilingData& tilingData)
{
    tilingData.core_num_use = static_cast<uint64_t>(tileCount);
    tilingData.num_q_heads = numQHeads;
    tilingData.num_kv_heads = numKHeads;
    tilingData.head_size = headSize;
    if (!mRope.empty()) {
        tilingData.mrope_section0 = mRope[0];
        tilingData.mrope_section1 = mRope[1];
        tilingData.mrope_section2 = mRope[2];
    }
    tilingData.q_leading_dimension = qStride;
    tilingData.k_leading_dimension = kStride;
    tilingData.isNeoxStyle = isNeoxStyle;

    // TilingCompute
    uint64_t numTokens = qOutShape[DIM_0];
    auto cosSinSize = cosSinCacheShape.size();
    uint64_t rotaryDim = cosSinCacheShape[cosSinSize - 1];
    uint64_t maxUbSize = 192 * 1024;  // A2
    uint64_t totalDataNum = numTokens;
    uint64_t dataTypeSize = FP32_DTYPE_SIZE;
    uint64_t front_core = totalDataNum % tilingData.core_num_use != 0 ?
                              static_cast<uint64_t>(totalDataNum % tilingData.core_num_use) :
                              tilingData.core_num_use;
    uint64_t tail_core = totalDataNum <= tilingData.core_num_use ? 0 : tilingData.core_num_use - front_core;
    uint64_t blockDim = front_core + tail_core;

    uint64_t numHeadsMax = numQHeads > numKHeads ? numQHeads : numKHeads;
    uint64_t allSize = tilingData.isNeoxStyle == 1 ?
                           static_cast<uint64_t>(numHeadsMax * (rotaryDim * 8 + headSize) * dataTypeSize) :
                           static_cast<uint64_t>(numHeadsMax * (rotaryDim * 10 + headSize) * dataTypeSize);
    uint64_t maxNPerLoopForUb = maxUbSize / allSize;  // ub每次能载入最大行数（包括所有计算数据）;

    uint64_t num_tokens_each_front_core = (totalDataNum + tilingData.core_num_use - 1) / tilingData.core_num_use;
    uint64_t loop_time_each_front_core =
        (num_tokens_each_front_core + maxNPerLoopForUb - 1) / static_cast<uint64_t>(maxNPerLoopForUb);

    uint64_t num_tokens_front_core_each_loop = loop_time_each_front_core == 1 ? num_tokens_each_front_core :
                                                                                maxNPerLoopForUb;
    uint64_t num_tokens_front_core_last_loop =
        loop_time_each_front_core == 1 ?
            0 :
            num_tokens_each_front_core - num_tokens_front_core_each_loop * (loop_time_each_front_core - 1);

    uint64_t num_tokens_each_tail_core = totalDataNum / tilingData.core_num_use;
    uint64_t loop_time_each_tail_core = (num_tokens_each_tail_core + maxNPerLoopForUb - 1) / maxNPerLoopForUb;
    uint64_t num_tokens_tail_core_each_loop = loop_time_each_tail_core <= 1 ? num_tokens_each_tail_core :
                                                                              maxNPerLoopForUb;
    uint64_t num_tokens_tail_core_last_loop =
        static_cast<uint64_t>(loop_time_each_tail_core) ==
                1 ?  // TODO：这里原本是loop_time_each_front_core，是否要改为loop_time_each_tail_core
            0 :
            num_tokens_each_tail_core - num_tokens_tail_core_each_loop * (loop_time_each_tail_core - 1);

    tilingData.num_tokens = numTokens;
    tilingData.rotary_dim = rotaryDim;
    tilingData.core_num_use = blockDim;
    tilingData.front_core = front_core;
    tilingData.tail_core = tail_core;
    tilingData.num_tokens_each_front_core = num_tokens_each_front_core;
    tilingData.loop_time_each_front_core = loop_time_each_front_core;
    tilingData.num_tokens_front_core_each_loop = num_tokens_front_core_each_loop;
    tilingData.num_tokens_front_core_last_loop = num_tokens_front_core_last_loop;
    tilingData.num_tokens_each_tail_core = num_tokens_each_tail_core;
    tilingData.loop_time_each_tail_core = loop_time_each_tail_core;
    tilingData.num_tokens_tail_core_each_loop = num_tokens_tail_core_each_loop;
    tilingData.num_tokens_tail_core_last_loop = num_tokens_tail_core_last_loop;

    return ge::GRAPH_SUCCESS;
}
#endif //MEGAKERNEL_ROPE_TILING_H