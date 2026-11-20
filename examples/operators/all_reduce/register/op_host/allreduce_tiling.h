#ifdef ENABLE_PLATFORM_A3
//
// Created by x00464572 on 2025/11/20.
//

#ifndef ALLREDUCE_TILING_H
#define ALLREDUCE_TILING_H
#include <cstdint>

struct AllReduceTilingData {
    uint32_t len;
    uint32_t rank;
    uint32_t rankSize;
};
#endif //ALLREDUCE_TILING_H

#else
//
// Created by x00464572 on 2025/11/20.
//

#ifndef ALLREDUCE_TILING_H
#define ALLREDUCE_TILING_H
#include <cstdint>

constexpr uint32_t ALL_REDUCE_SYNC_FLAG_STRIDE = 16;

struct AllReduceTilingData {
    uint32_t len;
    uint32_t rowSize;
    uint32_t rank;
    uint32_t rankSize;
};
#endif //ALLREDUCE_TILING_H
#endif
