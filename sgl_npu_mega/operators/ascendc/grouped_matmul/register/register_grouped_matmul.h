#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
struct GroupedMatmulOpArgs {
    uint64_t M, N, K;
    uint64_t TN;
    // ldn = full N dimension for NZ layout stride calculation (like BLAS ldb).
    // N (TN) is the tile size for N-direction splitting. ldn is the full N.
    // args layout: args_ptr[0]=M, [1]=N, [2]=K, [3]=TN, [4]=ldn, [5]=numGroups.
    uint64_t ldn;
    // numGroups is used by the _mk wrapper and the tiling function.
    uint64_t numGroups;
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_grouped_matmul_up_gate, 1);
MK_DECLARE_OP(tiled_grouped_matmul_up_gate_nsplit, 1);
MK_DECLARE_OP(tiled_grouped_matmul_down, 1);
