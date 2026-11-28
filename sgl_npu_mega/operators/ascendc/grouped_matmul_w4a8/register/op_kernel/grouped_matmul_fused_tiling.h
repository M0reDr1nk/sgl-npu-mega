#pragma once
#include <cstdint>

// Shared host/device ABI for the UB epilogues; independent of legacy tiling.
struct GroupedMatmulFusedArgs {
    uint64_t m, n, k, numExperts, lanes;
    uint64_t topk, hasSkip, dumpIntermediates;
    float routedScale;
    uint32_t pipelineDepth;
    uint32_t tileN;
    uint32_t balanceGateTail;
};
