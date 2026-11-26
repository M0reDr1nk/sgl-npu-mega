#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
struct GroupedMatmulOpArgs {
    uint64_t M, N, K;
    uint64_t numGroups;
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_grouped_matmul_w8a8, 1);
MK_DECLARE_OP(tiled_grouped_matmul_w8a8_nd, 1);
