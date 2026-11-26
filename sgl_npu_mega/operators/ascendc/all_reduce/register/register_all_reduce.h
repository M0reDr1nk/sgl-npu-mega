#pragma once
#include "blade.h"
#include "op_host/allreduce_tiling.h"

namespace mk::operators {

using namespace blade;
struct AllReduceOpArgs {
    AllReduceTilingData tilingData;
};

} // namespace mk::operators

#ifdef ENABLE_PLATFORM_A3
MK_DECLARE_OP(all_reduce, 1);
#else
#include <cstdlib>
#include <string>

MK_DECLARE_OP(all_reduce_onehot, 1);
MK_DECLARE_OP(all_reduce_publish, 2);
MK_DECLARE_OP(all_reduce_consume, 1);

namespace blade::ops {

inline bool useAllReduceOnehot(const GraphTensor &x)
{
    const char *switchValue = std::getenv("MK_ALLREDUCE_ONEHOT");
    const bool enabled = switchValue == nullptr || std::string(switchValue) != "0";
    const auto &shape = x.desc().shape;
    return enabled && !shape.empty() && shape[0] <= 8;
}

inline GraphTensor all_reduce(const OpAttributes &attrs, const GraphTensor &x)
{
    if (useAllReduceOnehot(x)) {
        return all_reduce_onehot(attrs, x);
    }
    const auto published = all_reduce_publish(attrs, x);
    return all_reduce_consume(attrs, published[0], published[1]);
}

inline GraphTensor all_reduce(const GraphTensor &x)
{
    return all_reduce(OpAttributes{}, x);
}

template <class NameArg,
    std::enable_if_t<blade::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>
inline GraphTensor all_reduce(NameArg &&name, const OpAttributes &attrs, const GraphTensor &x)
{
    auto instanceName = blade::detail::toOpNameView(std::forward<NameArg>(name));
    if (useAllReduceOnehot(x)) {
        return all_reduce_onehot(instanceName, attrs, x);
    }
    const auto published = all_reduce_publish(instanceName, attrs, x);
    return all_reduce_consume(std::string(instanceName) + "_consume", attrs,
        published[0], published[1]);
}

} // namespace blade::ops
#endif

#ifdef ENABLE_PLATFORM_A5
MK_DECLARE_OP(all_reduce_rsag_stage, 2);
MK_DECLARE_OP(all_reduce_rsag_scatter, 1);
MK_DECLARE_OP(all_reduce_rsag_publish, 1);
MK_DECLARE_OP(all_reduce_rsag_gather, 1);
#endif
