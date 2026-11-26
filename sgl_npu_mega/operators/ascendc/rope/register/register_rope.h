#pragma once
#include <cstdint>
#include "blade.h"
#include "op_host/rope_tiling_data.h"

namespace mk::operators {

using namespace blade;
using RopeOpArgs = RopeWithSinCosCacheTilingData;

} // namespace mk::operators

MK_DECLARE_OP(rope, 2);
