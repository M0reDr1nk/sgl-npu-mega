#pragma once
#include <cstdint>
#include "blade.h"

namespace mk::operators {

using namespace blade;
struct MatmulOpArgs {
    uint64_t M, N, K; // the shape of io tensor
    uint64_t TM, TN; // the shape of o tile
};

static blade::SchemaBuilder defineMatmulSchema();
static std::vector<blade::TileSize> MatmulTilingFunc(const OpTilingContext &ctx, MatmulOpArgs &tilingData);

} // namespace mk::operators


namespace blade::op_defs {
    struct TritonOperator {
        inline static constexpr std::string_view type = "TritonOperator";
        static constexpr size_t outputCount = 1;
        static_assert(outputCount > 0, "TritonOperator: output count must be positive");
    };
}

namespace blade::ops {
    template <class First, class... Rest,
        std::enable_if_t<!blade::detail::IsGraphOpNameArg<First>::value &&
                             !blade::detail::IsOpAttributes<First>::value,
            int> = 0>
    inline auto TritonOperator(const First &first, const Rest &...rest) {
        return blade::detail::callGraphTensorOp<blade::op_defs::TritonOperator::outputCount>(
            blade::op_defs::TritonOperator::type, blade::op_defs::TritonOperator::type, blade::OpAttributes{},
            first, rest...);
    }

    template <class... Inputs>
    inline auto TritonOperator(const blade::OpAttributes &attrs, const Inputs &...inputs) {
        return blade::detail::callGraphTensorOp<blade::op_defs::TritonOperator::outputCount>(
            blade::op_defs::TritonOperator::type, blade::op_defs::TritonOperator::type, attrs, inputs...);
    }

    template <class NameArg, class First, class... Rest,
        std::enable_if_t<blade::detail::IsGraphOpNameArg<NameArg>::value &&
                             !blade::detail::IsOpAttributes<First>::value,
            int> = 0>
    inline auto TritonOperator(NameArg &&name, const First &first, const Rest &...rest) {
        auto instanceName = blade::detail::toOpNameView(std::forward<NameArg>(name));
        return blade::detail::callGraphTensorOp<blade::op_defs::TritonOperator::outputCount>(
            blade::op_defs::TritonOperator::type, instanceName, blade::OpAttributes{}, first, rest...);
    }

    template <class NameArg, class... Inputs,
        std::enable_if_t<blade::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>
    inline auto TritonOperator(NameArg &&name, const blade::OpAttributes &attrs,
        const Inputs &...inputs) {
        auto instanceName = blade::detail::toOpNameView(std::forward<NameArg>(name));
        return blade::detail::callGraphTensorOp<blade::op_defs::TritonOperator::outputCount>(
            blade::op_defs::TritonOperator::type, instanceName, attrs, inputs...);
    }
}


MK_DECLARE_OP(Matmul, 1);
MK_DECLARE_OP(matmul_qkv, 1);
MK_DECLARE_OP(matmul_gate, 1);
MK_DECLARE_OP(matmul_lmhead, 1);