#pragma once
#include "blade.h"
#include "op_host/swiglu_group_quant_tiling_base.h"

namespace mk::operators {

using namespace blade;
using SwigluGroupQuantOpArgs = SwigluGroupQuantTilingData;

} // namespace mk::operators

MK_DECLARE_OP(swiglu_group_quant, 4);
