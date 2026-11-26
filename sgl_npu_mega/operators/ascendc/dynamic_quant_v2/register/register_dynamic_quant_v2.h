#pragma once
#include "blade.h"

namespace mk::operators {

blade::SchemaBuilder defineDynamicQuantV2Schema();
} // namespace mk::operators

MK_DECLARE_OP(dynamic_quant_v2, 3);