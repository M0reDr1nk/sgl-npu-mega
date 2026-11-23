#include "reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_tiling.h"
#include "ge_error_codes.h"
#include "aclnn/opdev/fp16_t.h"
using fp16_t = op::fp16_t;

enum DATA_TYPE {
    TENSOR_DTYPE_FLOAT16 = 0,
    TENSOR_DTYPE_BF16 = 1,
    TENSOR_DTYPE_FLOAT = 2,
};

namespace {
    constexpr uint32_t TILING_ID_DTYPE = 100000000;
    constexpr uint32_t TILING_ID_MLA = 1000000;
    constexpr uint32_t TILING_ID_MLA_FULL = 2000000;
    constexpr size_t DIM_0 = 0;
    constexpr size_t DIM_1 = 1;
    constexpr size_t DIM_2 = 2;

    constexpr uint32_t ALIGN = 32;
    constexpr uint32_t SMALL_SHAPE = 1000;
}


ge::graphStatus ReshapeAndCacheTilingND(std::vector<uint64_t> kShape, std::vector<uint64_t> vShape, uint64_t dataType,
                            uint32_t &tileCount, ReshapeAndCacheTilingData &tilingData,
                            uint32_t offsetK, uint32_t offsetV, uint32_t strideK, uint32_t strideV)
{
    uint32_t numTokens = static_cast<uint32_t>(kShape.at(DIM_0));
    uint32_t numHeads = static_cast<uint32_t>(kShape.at(DIM_1));
    uint32_t headSizeK = static_cast<uint32_t>(kShape.at(DIM_2));

    // MKI_CHECK(numTokens > 0 && numTokens <= INT_MAX, "numTokens is invalid", return false);
    // MKI_CHECK(numHeads > 0 && numHeads <= INT_MAX, "numHeads is invalid", return false);
    // MKI_CHECK(headSizeK > 0 && headSizeK <= INT_MAX, "headSizeK is invalid", return false);
    tilingData.numTokens = numTokens;
    tilingData.numHeads = numHeads;
    tilingData.headSizeK = headSizeK;
    switch (dataType) {
        case TENSOR_DTYPE_FLOAT16:
            tilingData.typeByte = static_cast<uint32_t>(sizeof(fp16_t));
            break;
        case TENSOR_DTYPE_BF16:
            tilingData.typeByte = static_cast<uint32_t>(sizeof(fp16_t));
            break;
        default: ;
    }

    uint32_t tilingKey = 0;
    uint32_t headSizeV = static_cast<uint32_t>(vShape.at(DIM_2));
    tilingData.headSizeV = static_cast<uint32_t>(headSizeV);
    tileCount = tilingData.numTokens < tileCount ? tilingData.numTokens : tileCount;
    bool isAlign = ((tilingData.numHeads * tilingData.headSizeK * tilingData.typeByte) % ALIGN == 0
        && (tilingData.numHeads * tilingData.headSizeV * tilingData.typeByte) % ALIGN == 0);
    if (tilingData.numTokens < SMALL_SHAPE && isAlign) {
        if (tilingData.headSizeK == headSizeV) {
            tilingKey = TILING_ID_DTYPE * tilingData.typeByte;
        } else {
            tilingKey = TILING_ID_DTYPE * tilingData.typeByte + TILING_ID_MLA;
        }
    } else {
        tilingKey = TILING_ID_DTYPE * tilingData.typeByte + TILING_ID_MLA_FULL;
    }

    tilingData.tilingKey = tilingKey;
    tilingData.offsetK = offsetK;
    tilingData.offsetV = offsetV;
    tilingData.strideK = strideK;
    tilingData.strideV = strideV;

//    PrintTiling(tilingData);
    return ge::GRAPH_SUCCESS;
}
