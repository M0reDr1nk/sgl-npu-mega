#pragma once
#include <cstdint>

// Shared tiling data: host computes, kernel reads from GM.
// Layout: {M,N,K,TM,TN} as 5 consecutive uint64_t values.
struct MatmulTilingData {
    uint64_t M, N, K;   // problem shape: M×K × K×N
    uint64_t TM, TN;    // output tile shape
};
