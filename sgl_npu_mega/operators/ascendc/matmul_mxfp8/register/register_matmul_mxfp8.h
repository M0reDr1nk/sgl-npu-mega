#ifndef MEGAKERNEL_REGISTER_MATMUL_MXFP8_H
#define MEGAKERNEL_REGISTER_MATMUL_MXFP8_H

#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
struct MatmulQuantOpArgs {
    uint64_t M, N, K; // the shape of io tensor
    uint64_t TM, TN;  // the shape of o tile
    uint64_t baseN;   // internal Cube N block
};
} // namespace mk::operators

MK_DECLARE_OP(matmul_mxfp8, 1);

#endif // MEGAKERNEL_REGISTER_MATMUL_MXFP8_H
