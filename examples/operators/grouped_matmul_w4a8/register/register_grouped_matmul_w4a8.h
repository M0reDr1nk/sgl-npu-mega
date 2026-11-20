#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

struct GroupedMatmulOpArgs {
    uint64_t M, N, K;
    uint64_t numGroups;
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_grouped_matmul_gateup_w4a8, 2);
MK_DECLARE_OP(tiled_grouped_matmul_down_w4a8, 2);
