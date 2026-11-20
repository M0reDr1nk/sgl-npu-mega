#ifndef ALLGATHER_TILING_H
#define ALLGATHER_TILING_H
#include <cstdint>

struct AllGatherTilingData {
    uint32_t len;       // total bytes of ONE rank's data: numTokens * vocabLocal * dtype_size
    uint32_t rank;
    uint32_t rankSize;
    uint32_t numTokens; // number of tokens (batch * seqLen) — needed for token-major output layout
};

#endif
