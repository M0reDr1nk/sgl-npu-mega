/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_token_unpermute_tiling.h
 * \brief
 */
#ifndef TILE_OPS_MOE_TOKEN_UNPERMUTE_TILING_H
#define TILE_OPS_MOE_TOKEN_UNPERMUTE_TILING_H

#include <cstdint>
#include <vector>
#include <cstddef>

// Forward-declare blade::DType so this shared header (also included by device-side
// kernel compilation, which lacks blade/builder/include in its include path) does
// NOT need to include common/types.h.  Host-side TUs (op_host tiling.cpp,
// register .cpp) include common/types.h themselves to get the full definition
// and blade::dtype_size().
namespace blade { enum class DType : uint8_t; }

namespace TileOps {

using StorageShape = std::vector<int64_t>;

enum class GraphStatus {
    GRAPH_SUCCESS = 0,
    GRAPH_FAILED = -1,
};

constexpr int64_t FLOAT_DATA_SIZE = 4;
constexpr int64_t MIN_BUFFER_NUM = 2;
constexpr int64_t ALIGN_512 = 512;
constexpr int64_t ALIGN_256 = 256;
constexpr int64_t QUE_NUM = 2;
constexpr int64_t CAST_NUM = 2;
constexpr int64_t TILINGKEY_PROBS = 1;
constexpr int64_t TILINGKEY_FLOAT16 = 2;
constexpr int64_t TILINGKEY_FLOAT = 4;
constexpr int64_t TILINGKEY_MIX_BF16 = 8;
constexpr int64_t TILINGKEY_MIX_FP16 = 16;
constexpr int64_t TILINGKEY_MIX_FP32 = 24;
constexpr int64_t TILINGKEY_DROPPAD = 1000;
constexpr int64_t MAX_HIDDEN_SIZE_310P = 10240;
constexpr int64_t ALIGN_128 = 128;

struct CoreParam {
    int64_t maxCoreMemery = 0;
    int64_t maxCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t remainMemerySpace = 0;
    int64_t bufferNum = 0;
    int64_t tilingKey = 0;
};

struct InputParam {
    int64_t tokensNum = 0;
    int64_t topK = 0;
    int64_t hiddenSize = 0;
    int64_t totalLength = 0;
    int64_t numOutTokens = 0;
    int64_t tokensDtypeSize = 0;
    int64_t indicesDtypeSize = 0;
    int64_t probsDtypeSize = 0;
    bool haveProbs = false;
};

struct TilingParam {
    int64_t length = 0;
    int64_t num = 0;
    int64_t remain = 0;
};

struct MoeTokenUnpermuteParam {
    InputParam input;
    TilingParam hiddenTiling;
    TilingParam tokenTiling;
    TilingParam tokenPerCore;
    CoreParam core;
};

struct MoeTokenUnpermuteInputShapes {
    std::vector<int> tokensShape;          // Input, permuted_tokens, 2D tensor
    std::vector<int> sortedIndicesShape;    // Input, sorted_indices, 1D tensor
    std::vector<int> probsShape;           // Input, probs, 2D tensor (empty if no probs)
    std::vector<int> outShape;             // Output, unpermuted_tokens, 2D tensor
};

struct MoeTokenUnpermuteInputDtypes {
    blade::DType tokensDtype{};            // permuted_tokens dtype (blade::DType::BF16 / FP16 / F32)
    blade::DType sortedIndicesDtype{};     // sorted_indices dtype (always blade::DType::I32)
    blade::DType probsDtype{};             // probs dtype (unused if no probs)
};

// Tiling data struct - must match the field order expected by the kernel.
// The kernel reads these fields via manual InitTilingData (field-by-field copy from GM).
// OpArgs struct in register_moe_token_unpermute.h must have the same field order.
struct MoeTokenUnpermuteTilingData {
    int64_t hidden_size = 0;
    int64_t top_k = 0;
    int64_t num_out_tokens = 0;
    int64_t hidden_splited_length = 0;
    int64_t hidden_splited_num = 0;
    int64_t hidden_splited_remain = 0;
    int64_t tokens_core_length = 0;
    int64_t tokens_core_remain = 0;
    int64_t tokens_splited_length = 0;
    int64_t tokens_splited_num = 0;
    int64_t tokens_splited_remain = 0;
    int64_t buffer_num = 0;
    int64_t usedCoreNum = 0;
    int64_t tilingKey = 0;
    int64_t workSpaceSize = 0;
};

// Main tiling entry point - called by register tiling func.
// maxCoreNum and ubSize are platform params (passed as macros from register).
// topK is from attrs (-1 if not provided, will be inferred from probs shape or default to 1).
GraphStatus Tiling4MoeTokenUnpermute(
    MoeTokenUnpermuteInputShapes &inputs,
    MoeTokenUnpermuteInputDtypes &dtypes,
    MoeTokenUnpermuteTilingData &tilingData,
    int64_t maxCoreNum,
    int64_t ubSize,
    int64_t topK);

}  // namespace TileOps
#endif // TILE_OPS_MOE_TOKEN_UNPERMUTE_TILING_H
