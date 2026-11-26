#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
// OpArgs layout matching swiglu_forward_mk_impl which reads args as uint64_t[8]:
//   [0]=rowLen, [1]=colLen, [2]=colLenPerTile, [3]=tileNumPerLine,
//   [4]=basicRowLen, [5]=basicColLen, [6]=dataType, [7]=numGroups
// struct SwigluForwardOpArgs {
//     uint64_t fields[8];
// };

}  // namespace mk::operators

MK_DECLARE_OP(swiglu_forward, 1);
MK_DECLARE_OP(swiglu_forward_2d, 1);