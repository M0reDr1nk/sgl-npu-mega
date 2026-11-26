#pragma once
#include "blade.h"

namespace mk::operators {
using namespace blade;
blade::SchemaBuilder defineDynamicMxQuantSchema();
blade::SchemaBuilder defineDynamicMxQuant3DSchema();
} // namespace mk::operators

MK_DECLARE_OP(dynamic_mx_quant, 2);
MK_DECLARE_OP(dynamic_mx_quant_3d, 2);