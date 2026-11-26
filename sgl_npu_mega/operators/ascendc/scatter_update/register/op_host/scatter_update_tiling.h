#ifndef SCATTER_UPDATE_TILING_H
#define SCATTER_UPDATE_TILING_H

#include <cstdint>

namespace mk::operators {

using namespace blade;
struct ScatterUpdateTilingData {
    uint32_t totalRows;         // data 总行数 M
    uint32_t rowSize;           // 每行大小 N
    uint32_t updateRows;        // 更新总行数 K
    uint32_t indicesDim;        // indices 维度 (1)
    uint32_t dtypeSize;         // 数据类型大小
    uint32_t dtypeKey;          // 数据类型 key: 1=uint8/FP8, 2=bf16/fp16, 3=float32, 4=int32, 5=int64
    uint32_t updateBlockRows;   // 每个 tile 处理的更新行数
    uint32_t numCores;          // tile 数 (= 逻辑 tile 个数)
    uint32_t isFp8;             // 是否是 FP8
    uint32_t indicesDtypeSize;  // indices 元素字节数 (4=I32, 8=I64)
};

} // namespace mk::operators

#endif