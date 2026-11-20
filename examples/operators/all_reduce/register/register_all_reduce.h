#pragma once
#include "blade.h"
#include "op_host/allreduce_tiling.h"

namespace mk::operators {

struct AllReduceOpArgs {
    AllReduceTilingData tilingData;
};

} // namespace mk::operators

MK_DECLARE_OP(all_reduce, 1);
