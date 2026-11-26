#pragma once
#include "blade.h"
#include "op_host/allgather_tiling.h"

namespace mk::operators {

using namespace blade;
struct AllGatherOpArgs {
    AllGatherTilingData tilingData;
};

} // namespace mk::operators

#ifdef ENABLE_PLATFORM_A3
MK_DECLARE_OP(all_gather, 1);
#else
#include <cstdlib>
#include <string>

MK_DECLARE_OP(all_gather_onehot, 1);
MK_DECLARE_OP(all_gather_publish, 2);
MK_DECLARE_OP(all_gather_consume, 1);

namespace blade::ops {

inline bool useAllGatherOnehot(const GraphTensor &x)
{
    const char *switchValue = std::getenv("MK_ALL_GATHER_ONEHOT");
    const bool enabled = switchValue == nullptr || std::string(switchValue) != "0";
    const auto &shape = x.desc().shape;
    return enabled && !shape.empty() && shape[0] <= 8;
}

inline GraphTensor all_gather(
    const OpAttributes &attrs, const GraphTensor &x, const GraphTensor &allgatherRanks)
{
    if (useAllGatherOnehot(x)) {
        return all_gather_onehot(attrs, x, allgatherRanks);
    }
    const auto published = all_gather_publish(attrs, x, allgatherRanks);
    return all_gather_consume(attrs, published[0], published[1], allgatherRanks);
}

inline GraphTensor all_gather(const GraphTensor &x, const GraphTensor &allgatherRanks)
{
    return all_gather(OpAttributes{}, x, allgatherRanks);
}

} // namespace blade::ops
#endif  // ENABLE_PLATFORM_A3
