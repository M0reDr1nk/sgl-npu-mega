#pragma once
#include "blade.h"
#include "op_host/common_type.hpp"

namespace mk::operators {

using namespace blade;
// The 4-param wrapper kernel (tiled_fai_mk_op.cpp) reads ios/args
// matching the schema order defined in register_fai.cpp:
//   .inputs("q", "k", "v", "mask", "blockTables", "qSeq", "kvSeq",
//           "faiWorkspace_s", "faiWorkspace_p", "faiWorkspace_o",
//           "faiWorkspace_oUpdate", "faiWorkspace_tilingDevice")
//   .outputs("o")
//
// Device memory layout for this op:
//   ios region (128 bytes = io[0..15]):
//     io[0..6]  = q,k,v,mask,blockTables,qSeq,kvSeq (schema inputs 0-6)
//     io[7..11] = workspace_s,p,o,oUpdate,tilingDevice (schema inputs 7-11, Managed)
//     io[12]    = o (schema output)
//     io[13..15] = unused
//
//   args (tilingData) region — FaiOpArgs:
//     args_ptr[0] = batch
//     args_ptr[1] = numHeadsTotal
//     args_ptr[2] = q_seq_len
//     args_ptr[3] = numHeadsInTile
//     args_ptr[4] = kvHeadsInTile
//     args_ptr[5] = headDim
//     args_ptr[6+] = faTilingData (FATilingData struct, read directly by kernel)

struct FaiOpArgs {
    uint64_t batch;
    uint64_t numHeadsTotal;
    uint64_t q_seq_len;
    uint64_t numHeadsInTile;
    uint64_t kvHeadsInTile;
    uint64_t headDim;
    FATilingData faTilingData;  // saved during tiling, kernel reads directly from args
};

} // namespace mk::operators

MK_DECLARE_OP(tiled_fai, 1);
