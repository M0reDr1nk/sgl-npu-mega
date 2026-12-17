#include "blade.h"
#include "op_host/kda_conv_recurrent_onorm_tiling.h"

#include <limits>
#include <stdexcept>
#include <vector>

MK_DECLARE_OP(kda_conv_recurrent_onorm_direct, 3);

namespace mk::operators {
using namespace blade;

SchemaBuilder defineKdaChainSchema(bool direct);
std::vector<TileSize> tileKdaChain(const OpTilingContext &, KdaChainTiling &, bool direct);

SchemaBuilder defineKdaDirectSchema()
{
    return defineKdaChainSchema(true);
}

std::vector<TileSize> tileKdaDirect(const OpTilingContext &ctx, KdaChainDirectTiling &data)
{
    auto tiles = tileKdaChain(ctx, data.chain, true);
    const auto &temporal = ctx.inputs[15];
    const auto &source = ctx.inputs[16];
    if (temporal.dtype != DType::F32 || temporal.shape.size() != 4 || temporal.shape[0] <= 0 ||
        temporal.shape[0] > std::numeric_limits<uint32_t>::max() || temporal.shape[1] != 8 ||
        temporal.shape[2] != 128 || temporal.shape[3] != 128 ||
        source.dtype != DType::I64 || source.shape.size() != 1 || source.shape[0] != data.chain.batch) {
        throw std::runtime_error("Invalid KDA committed state or source slot binding");
    }
    data.temporalSlots = static_cast<uint32_t>(temporal.shape[0]);
    return tiles;
}
}  // namespace mk::operators

MK_DEFINE_OP(kda_conv_recurrent_onorm_direct,
    mk::operators::KdaChainDirectTiling,
    mk::operators::defineKdaDirectSchema,
    mk::operators::tileKdaDirect,
    {
        "kda_conv_recurrent_onorm_direct",
        "kda_conv_recurrent_onorm_direct",
        "./operators/kda_conv_recurrent_onorm/op_kernel/kda_conv_recurrent_onorm_direct.cpp",
        blade::TileOpTypeVector,
    });
