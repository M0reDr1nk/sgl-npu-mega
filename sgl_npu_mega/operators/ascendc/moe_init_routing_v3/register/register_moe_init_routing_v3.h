#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
#ifndef MK_MOE_V3_ARCH35_GATHER_OUT_COMPUTE_TILING_DATA_DEFINED
#define MK_MOE_V3_ARCH35_GATHER_OUT_COMPUTE_TILING_DATA_DEFINED
#pragma pack(1)
struct MoeV3Arch35GatherOutComputeTilingData {
    int64_t needCoreNum{0};
    int64_t perCoreIndicesElements{0};
    int64_t lastCoreIndicesElements{0};
    int64_t perCoreIndicesLoops{0};
    int64_t perCorePerLoopIndicesElements{0};
    int64_t perCoreLastLoopIndicesElements{0};
    int64_t lastCoreIndicesLoops{0};
    int64_t lastCorePerLoopIndicesElements{0};
    int64_t lastCoreLastLoopIndicesElements{0};
    int64_t colsLoops{0};
    int64_t perLoopCols{0};
    int64_t lastLoopCols{0};
    int64_t activeNum{0};
    int64_t xCopyInQueueBufferNum{2};
    int64_t useCompactGatherOutDropPad{0};
};
#pragma pack()
#endif

#pragma pack(1)
struct MoeInitRoutingV3OpArgs {
    // 8 void* placeholder fields matching kernel's MoeInitRoutingV3TilingData layout.
    // Kernel reads GM addresses from ios[], not args, but InitTilingData() expects
    // coreNum at offset 8*sizeof(void*) = 64, so these placeholders are required.
    // Note: ios[] layout changed (assist removed), but these placeholders are for
    // the kernel's internal struct alignment, not for ios[] mapping.
    void* x = nullptr;
    void* rowIdx = nullptr;
    void* expertIdx = nullptr;
    void* expandedX = nullptr;
    void* expandedRowIdx = nullptr;
    void* expandedExpertIdx = nullptr;
    void* workspace = nullptr;
    void* assist = nullptr;  // placeholder for alignment, kernel reads assist from __gm__ const
    void* expertTokensCount;

    int64_t coreNum = 0;
    int64_t n = 0;
    int64_t cols = 0;
    int64_t k = 0;
    int64_t expertEnd = 0;
    int64_t expertStart = 0;
    int64_t actualExpertNum = 0;
    int64_t expertNum = 0;
    int64_t expertTokensNumType = 0;
    int64_t expertTokensNumFlag = 0;
    int64_t dropPadMode = 0;
    int64_t rowIdxType = 0;
    int64_t quantMode = 0;
    int64_t isInputScale = 0;
    int64_t isInputOffset = 0;
    int64_t gatherFirstFullload = 0;
    int64_t activeNum = 0;
    int64_t expertCapacity = 0;
    MoeV3Arch35GatherOutComputeTilingData gatherOutComputeParamsOp;
    int64_t tilingkey = 0;
};
#pragma pack()

} // namespace mk::operators

MK_DECLARE_OP(moe_init_routing_v3, 2);
