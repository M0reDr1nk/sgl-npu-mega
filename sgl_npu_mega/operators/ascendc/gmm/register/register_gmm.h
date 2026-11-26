#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
// GmmOpArgs: 平铺到 kernel args[] 的参数, 字段顺序与 op_kernel/gmm.cpp 的 GmmArgIndex
// 枚举一一对应:
//   M, N, K, numGroups, coreNum, groupSize, baseM, baseN, baseK, stepKb,
//   mainBlockCount, mainBlockSize, firstTailBlockCount, firstTailBlockSize,
//   secondTailBlockCount, secondTailBlockSize, groupListType, hasBias
struct GmmOpArgs {
    uint64_t M;
    uint64_t N;
    uint64_t K;
    uint64_t numGroups;
    uint64_t coreNum;
    uint64_t groupSize;      // 32 (MX)
    uint64_t baseM;          // 256
    uint64_t baseN;          // 256
    uint64_t baseK;          // 64
    uint64_t stepKb;         // 4
    uint64_t mainBlockCount;
    uint64_t mainBlockSize;
    uint64_t firstTailBlockCount;
    uint64_t firstTailBlockSize;
    uint64_t secondTailBlockCount;
    uint64_t secondTailBlockSize;
    uint64_t groupListType;  // 0 = cumsum
    uint64_t hasBias;        // 0
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_gmm, 1);
