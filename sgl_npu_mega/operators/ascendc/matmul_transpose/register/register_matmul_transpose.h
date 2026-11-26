#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
struct MatmulTransposeOpArgs {
    uint64_t M, N, K;
    uint64_t numBatchs;
};

} // namespace mk::operators

MK_DECLARE_OP(matmul_transpose, 1);
