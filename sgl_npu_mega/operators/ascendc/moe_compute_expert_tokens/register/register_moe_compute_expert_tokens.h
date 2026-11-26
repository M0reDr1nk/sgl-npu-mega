#ifndef REGISTER_MOE_COMPUTE_EXPERT_TOKENS_H
#define REGISTER_MOE_COMPUTE_EXPERT_TOKENS_H
#include <cstdint>
#include "blade.h"
#include "./op_host/moe_compute_expert_tokens_tiling.h"

namespace mk::operators {

using namespace blade;
struct MoeComputeExpertTokensOpArgs {
    TileOps::MoeComputeExpertTokensTilingData tilingData;
};

} // namespace mk::operators

MK_DECLARE_OP(moe_compute_expert_tokens, 1);

#endif