#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K; // the shape of io tensor
    uint64_t TM, TN; // the shape of o tile
};

static mk::SchemaBuilder defineMatmulSchema();
static std::vector<mk::TileSize> MatmulTilingFunc(const OpTilingContext &ctx, MatmulOpArgs &tilingData);

} // namespace mk::operators


namespace mk::op_defs {
    struct TritonOperator {
        inline static constexpr std::string_view type = "TritonOperator";
        static constexpr size_t outputCount = 1;
        static_assert(outputCount > 0, "TritonOperator: output count must be positive");
    };
}

namespace mk::ops {
    template <class First, class... Rest,
        std::enable_if_t<!mk::detail::IsGraphOpNameArg<First>::value &&
                             !mk::detail::IsOpAttributes<First>::value,
            int> = 0>
    inline auto TritonOperator(const First &first, const Rest &...rest) {
        return mk::detail::callGraphTensorOp<mk::op_defs::TritonOperator::outputCount>(
            mk::op_defs::TritonOperator::type, mk::op_defs::TritonOperator::type, mk::OpAttributes{},
            first, rest...);
    }

    template <class... Inputs>
    inline auto TritonOperator(const mk::OpAttributes &attrs, const Inputs &...inputs) {
        return mk::detail::callGraphTensorOp<mk::op_defs::TritonOperator::outputCount>(
            mk::op_defs::TritonOperator::type, mk::op_defs::TritonOperator::type, attrs, inputs...);
    }

    template <class NameArg, class First, class... Rest,
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value &&
                             !mk::detail::IsOpAttributes<First>::value,
            int> = 0>
    inline auto TritonOperator(NameArg &&name, const First &first, const Rest &...rest) {
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));
        return mk::detail::callGraphTensorOp<mk::op_defs::TritonOperator::outputCount>(
            mk::op_defs::TritonOperator::type, instanceName, mk::OpAttributes{}, first, rest...);
    }

    template <class NameArg, class... Inputs,
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>
    inline auto TritonOperator(NameArg &&name, const mk::OpAttributes &attrs,
        const Inputs &...inputs) {
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));
        return mk::detail::callGraphTensorOp<mk::op_defs::TritonOperator::outputCount>(
            mk::op_defs::TritonOperator::type, instanceName, attrs, inputs...);
    }
}


MK_DECLARE_OP(Matmul, 1);
MK_DECLARE_OP(matmul_qkv, 1);
MK_DECLARE_OP(matmul_gate, 1);
MK_DECLARE_OP(matmul_lmhead, 1);