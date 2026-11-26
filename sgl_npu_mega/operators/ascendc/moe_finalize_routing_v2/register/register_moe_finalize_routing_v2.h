#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
// Kernel includes "../tiling/moe_finalize_routing_v2_tiling.h" which defines
// MoeFinalizeRoutingV2TilingData WITHOUT void* pointer fields.
// The struct starts directly with int64_t totalCoreNum.
// The kernel reads GM addresses from ios[], not from the tiling struct.
// So our OpArgs must also NOT have void* placeholder fields — they would
// shift all numeric fields to wrong offsets.
struct MoeFinalizeRoutingV2OpArgs {
    int64_t totalCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t skip2IsNull = 0;
    int64_t biasRowNum = 0;
    int64_t totalRowNum = 0;
    int64_t H = 0;
    int64_t normalH = 0;
    int64_t unnormalH = 0;
    int64_t hSliceNum = 0;
    int64_t normalK = 0;
    int64_t unnormalK = 0;
    int64_t kSliceNum = 0;
    int64_t K = 0;
    int64_t normalCoreHandleNum = 0;
    int64_t normalCoreLoopNum = 0;
    int64_t normalCoreHandleNumPerLoop = 0;
    int64_t normalCoreHandleNumTailLoop = 0;
    int64_t tailCoreHandleNum = 0;
    int64_t tailCoreLoopNum = 0;
    int64_t tailCoreHandleNumPerLoop = 0;
    int64_t tailCoreHandleNumTailLoop = 0;
    int64_t tilingKey = 0;
    int64_t skip1IsNull = 0;
    int64_t dropPadMode = 0;
    int64_t scalesIsNull = 0;
    int64_t workSpaceSize = 0;
    int64_t nHParallelMode = 0;
    int64_t scalesDataType = 0;
    int64_t roundRoutedBeforeSkip = 0;
};

} // namespace mk::operators

MK_DECLARE_OP(moe_finalize_routing_v2, 1);
