#pragma once
#include "blade.h"
#include "op_host/moe_gating_top_k_tiling.h"

namespace mk::operators {

using namespace blade;
using MoeGatingTopKOpArgs = MoeGatingTopKRegbaseTilingData;

} // namespace mk::operators

MK_DECLARE_OP(moe_gating_topk, 3);
