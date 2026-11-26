#pragma once
#include "blade.h"

namespace mk::operators {
using namespace blade;
blade::SchemaBuilder defineDynamicQuantV2Schema();
} // namespace mk::operators

MK_DECLARE_OP(dynamic_quant_v2, 3);