#pragma once
#include <cstdint>
#include "blade.h"
#include "../../swiglu_group_quant/register/op_host/swiglu_group_quant_tiling_base.h"
#include "op_kernel/grouped_matmul_fused_tiling.h"

namespace mk::operators {

using namespace blade;
struct GroupedMatmulOpArgs {
    uint64_t M, N, K;
    uint64_t numGroups;
    uint64_t expertTileCount = 1;
};

struct GroupedMatmulSwigluOpArgs {
    GroupedMatmulOpArgs matmul;
    SwigluGroupQuantTilingData swiglu;
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_grouped_matmul_gateup_w4a8, 2);
MK_DECLARE_OP(tiled_grouped_matmul_down_w4a8, 2);
MK_DECLARE_OP(tiled_grouped_matmul_down_nsplit_w4a8, 2);
MK_DECLARE_OP(tiled_grouped_matmul_gateup_swiglu_w4a8, 5);
MK_DECLARE_OP(tiled_grouped_matmul_gateup_swiglu_ub_w4a8, 5);
MK_DECLARE_OP(tiled_grouped_matmul_finalize_ub_w4a8, 2);
