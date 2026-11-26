#pragma once

#include <cstdint>
#include "../../../common/moe_ep_workspace.h"

namespace mk::operators {

using namespace blade;
struct MoeCombineTilingData {
    uint32_t rank{0};
    uint32_t rankSize{1};
    uint32_t globalExpertNum{0};
    uint32_t localExpertNum{0};
    uint32_t sendRows{0};
    uint32_t recvCapacityRows{0};
    uint32_t hiddenSize{0};
};

} // namespace mk::operators
