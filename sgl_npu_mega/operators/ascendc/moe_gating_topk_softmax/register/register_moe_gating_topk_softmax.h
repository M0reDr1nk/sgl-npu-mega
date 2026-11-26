#pragma once
#include "blade.h"
#include "op_host/moe_gating_top_k_softmax_tiling_def.h"

namespace mk::operators {

using namespace blade;
using MoeGatingTopKOpArgs = MoeGatingTopKSoftmaxPerfTilingData;

} // namespace mk::operators

MK_DECLARE_OP(moe_gating_topk_softmax, 3);
