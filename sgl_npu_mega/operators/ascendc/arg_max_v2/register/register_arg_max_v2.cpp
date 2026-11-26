/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel 注册端
 */

#include "register_arg_max_v2.h"
#include "op_host/arg_max_v2_tiling.h"
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include "blade.h"

namespace mk::operators {

using namespace blade;

static uint32_t MapDTypeToArgMaxV2(blade::DType dtype) {
    switch (dtype) {
        case DType::FP16: return ARG_MAX_V2_DTYPE_FP16;
        case DType::F32:  return ARG_MAX_V2_DTYPE_FLOAT;
        case DType::I32:  return ARG_MAX_V2_DTYPE_INT32;
        case DType::BF16: return ARG_MAX_V2_DTYPE_BF16;
        default:          return ARG_MAX_V2_DTYPE_FLOAT;
    }
}

static uint32_t GetElementSize(blade::DType dtype) {
    switch (dtype) {
        case DType::FP16: return 2;
        case DType::BF16: return 2;
        case DType::F32:  return 4;
        case DType::I32:  return 4;
        default:          return 4;
    }
}

blade::SchemaBuilder defineArgMaxV2Schema() {
    using namespace blade;
    auto op = schemaBuilder("arg_max_v2").inputs("logits").outputs("token_ids");

    op.output("token_ids")
        .like(op.input("logits"))
        .shape({ dim("logits", 0) })
        .dtype(DType::I32)
        .poolHint(MemoryPool::Recyclable);

    op.outputTile("token_ids")
        .tileDims("m")
        .reads("logits", { axismap::dim("m"), axismap::all() });
    op.inlineSync();

    return op;
}

std::vector<blade::TileSize> ArgMaxV2TilingFunc(const OpTilingContext &ctx, ArgMaxV2OpArgs &tilingData) {
    const auto &logitsDesc = ctx.inputs[0];
    int64_t batch = logitsDesc.shape[0];
    int64_t vocabSize = logitsDesc.shape[1];

    constexpr uint64_t BLOCK_ELEMENTS = 16384; 
    uint16_t cutRSize = static_cast<uint16_t>(std::min((uint64_t)vocabSize, BLOCK_ELEMENTS));

    // 初始化所有字段为0，避免未初始化的值导致 kernel 执行异常
    std::memset(&tilingData, 0, sizeof(ArgMaxV2OpArgs));

    tilingData.batch = static_cast<uint64_t>(batch);
    tilingData.vocabSize = static_cast<uint64_t>(vocabSize);
    tilingData.strideBatch = static_cast<uint64_t>(vocabSize);
    tilingData.realCoreNum = 1;
    tilingData.blkFactor = cutRSize;
    tilingData.inputDtype = MapDTypeToArgMaxV2(logitsDesc.dtype);
    tilingData.elementSize = GetElementSize(logitsDesc.dtype);

    // 输出 token_ids 是 1D (shape=[batch])。tileSizes={1} 表示沿第 0 维按每份 1 个元素切分,
    // 得到 batch 个 tile: 每行一个 tile, tileId == 批内行号, kernel 用 tId 直接定位行。
    return {
        TileSize{"token_ids", std::vector<int64_t>{1}}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(arg_max_v2,
    ArgMaxV2OpArgs,
    mk::operators::defineArgMaxV2Schema,
    mk::operators::ArgMaxV2TilingFunc,
    {
        "tiled_arg_max_v2",
        "arg_max_v2",
        "./operators/arg_max_v2/kernel/arg_max_v2.cpp",
        blade::TileOpTypeVector,
    }
);