#include "blade.h"
#include "op_host/kda_conv_recurrent_onorm_tiling.h"

#include <stdexcept>
#include <vector>

MK_DECLARE_OP(kda_conv_recurrent_onorm, 3);

namespace mk::operators {
using namespace blade;

SchemaBuilder defineKdaChainSchema(bool direct)
{
    auto op = schemaBuilder(direct ? "kda_conv_recurrent_onorm_direct" : "kda_conv_recurrent_onorm")
        .inputs("qkv", "beta", "gate", "g", "weight", "norm", "a_log", "bias", "slots",
                "accepted", "bounds", "indices", "invalid", "conv", "state");
    if (direct) {
        op.inputs("temporal", "source_slots");
    }
    op.outputs("normed", "conv_ref", "state_ref");
    op.output("normed").like(op.input("gate"))
        .shape({dim("gate", 0), dim("gate", 1), dim("gate", 2)}).poolHint(MemoryPool::Recyclable);
    op.output("conv_ref").like(op.input("conv"))
        .shape({dim("conv", 0), dim("conv", 1), dim("conv", 2)}).poolHint(MemoryPool::External);
    op.output("state_ref").like(op.input("state"))
        .shape({dim("state", 0), dim("state", 1), dim("state", 2), dim("state", 3)}).poolHint(MemoryPool::External);

    // Every lane sees the complete bindings. Dynamic slots cannot be tiled on the host.
    const auto full = axismap::all();
    op.outputTile("normed").tileDims("t", "h", "d")
        .reads("qkv", {full, full}).reads("beta", {full, full})
        .reads("gate", {full, full, full}).reads("g", {full, full, full})
        .reads("weight", {full, full}).reads("norm", {full})
        .reads("a_log", {full}).reads("bias", {full})
        .reads("slots", {full}).reads("accepted", {full}).reads("bounds", {full})
        .reads("indices", {full}).reads("invalid", {full})
        .reads("conv", {full, full, full}).reads("state", {full, full, full, full});
    op.outputTile("conv_ref").tileDims("s", "w", "c")
        .reads("conv", {full, full, full}).reads("qkv", {full, full})
        .reads("slots", {full}).reads("accepted", {full}).reads("invalid", {full})
        .reads("bounds", {full}).reads("indices", {full});
    op.outputTile("state_ref").tileDims("s", "h", "v", "k")
        .reads("state", {full, full, full, full}).reads("indices", {full})
        .reads("bounds", {full}).reads("invalid", {full}).reads("slots", {full})
        .reads("accepted", {full}).reads("conv", {full, full, full})
        .reads("qkv", {full, full}).reads("weight", {full, full})
        .reads("beta", {full, full}).reads("gate", {full, full, full})
        .reads("a_log", {full}).reads("bias", {full});
    if (direct) {
        for (const char *name : {"normed", "conv_ref", "state_ref"}) {
            op.outputTile(name).reads("temporal", {full, full, full, full}).reads("source_slots", {full});
        }
    }
    return op;
}

std::vector<TileSize> tileKdaChain(const OpTilingContext &ctx, KdaChainTiling &data, bool direct)
{
    const auto &in = ctx.inputs;
    if (in.size() != (direct ? 17u : 15u) || in[8].shape.size() != 1 || in[0].shape.size() != 2 ||
        in[13].shape.size() != 3 || in[14].shape.size() != 4) {
        throw std::runtime_error("Invalid kda_conv_recurrent_onorm bindings");
    }
    const int64_t tokens = in[0].shape[0], batch = in[8].shape[0];
    const int64_t width = batch > 0 ? tokens / batch : 0;
    const int64_t convSlots = in[13].shape[0], stateSlots = in[14].shape[0];
    if (batch < 1 || tokens != batch * width || (width != 4 && width != 6 && width != 8) ||
        in[0].shape[1] != 3072 || convSlots <= 0 || in[13].shape[1] != width + 2 ||
        in[13].shape[2] != 3072 || stateSlots < tokens || in[14].shape[1] != 8 ||
        in[14].shape[2] != 128 || in[14].shape[3] != 128) {
        throw std::runtime_error("Invalid GLM-5.3-Flash Verify geometry");
    }
    data = {uint32_t(batch), uint32_t(width), uint32_t(convSlots), uint32_t(stateSlots),
            uint32_t(ctx.attrs.get<int64_t>("beta_fp32", 0))};
    const auto blocks = kdaChainBlocks(data.batch);
    return {repeatedTile("normed", {tokens, 8, 128}, blocks),
            repeatedTile("conv_ref", {convSlots, width + 2, 3072}, blocks),
            repeatedTile("state_ref", {stateSlots, 8, 128, 128}, blocks)};
}

SchemaBuilder defineKdaPreseedSchema()
{
    return defineKdaChainSchema(false);
}

std::vector<TileSize> tileKdaPreseed(const OpTilingContext &ctx, KdaChainTiling &data)
{
    return tileKdaChain(ctx, data, false);
}
}  // namespace mk::operators

MK_DEFINE_OP(kda_conv_recurrent_onorm,
    mk::operators::KdaChainTiling,
    mk::operators::defineKdaPreseedSchema,
    mk::operators::tileKdaPreseed,
    {
        "kda_conv_recurrent_onorm",
        "kda_conv_recurrent_onorm",
        "./operators/kda_conv_recurrent_onorm/op_kernel/kda_conv_recurrent_onorm.cpp",
        blade::TileOpTypeVector,
    });
