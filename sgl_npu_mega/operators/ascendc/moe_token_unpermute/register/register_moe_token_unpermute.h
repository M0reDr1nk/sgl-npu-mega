#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
// OpArgs struct - must be trivially copyable and match the field order of
// TileOps::MoeTokenUnpermuteTilingData in op_host/moe_token_unpermute_tiling.h.
// The kernel reads tiling data via manual field-by-field copy (InitTilingData),
// so the field order and types must be identical.
struct MoeTokenUnpermuteOpArgs {
    int64_t hidden_size = 0;
    int64_t top_k = 0;
    int64_t num_out_tokens = 0;
    int64_t hidden_splited_length = 0;
    int64_t hidden_splited_num = 0;
    int64_t hidden_splited_remain = 0;
    int64_t tokens_core_length = 0;
    int64_t tokens_core_remain = 0;
    int64_t tokens_splited_length = 0;
    int64_t tokens_splited_num = 0;
    int64_t tokens_splited_remain = 0;
    int64_t buffer_num = 0;
    int64_t usedCoreNum = 0;
    int64_t tilingKey = 0;
    int64_t workSpaceSize = 0;
};

} // namespace mk::operators

MK_DECLARE_OP(moe_token_unpermute, 1);
