#ifndef ADD_TILING_H
#define ADD_TILING_H

#include <cstdint>

struct AddOpTilingData {
    uint32_t numRow;        // M (矩阵总行数)
    uint32_t numCol;        // N (矩阵总列数)
    uint32_t blockRows;     // 每个 AI Core 处理的行数
    uint32_t x2Broadcast;   // 0=普通, 1=广播 [1, N], 2=广播 [N] (一维)
    uint32_t dtypeKey;      // 数据类型映射: 1=FP16, 2=FP32, 3=BF16, 4=I32, 5=I64
};

#endif // ADD_TILING_H