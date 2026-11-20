#pragma once
#include "blade.h"
#include "op_host/allgather_tiling.h"

namespace mk::operators {

struct AllGatherOpArgs {
    AllGatherTilingData tilingData;
};

} // namespace mk::operators

MK_DECLARE_OP(all_gather, 1);
