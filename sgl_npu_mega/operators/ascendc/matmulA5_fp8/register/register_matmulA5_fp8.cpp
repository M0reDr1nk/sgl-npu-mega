#include "register_matmulA5_fp8.h"

#include <algorithm>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

using namespace blade;

static blade::SchemaBuilder defineMatmulSchema() {
    using namespace blade;
    auto op = schemaBuilder("MatmulA5_fp8").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0) * dim("B", 3)}).dtype(DType::F32);
    op.coarse();
    op.inlineSync();
    return op;
}

static std::vector<blade::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0] * ctx.inputs[1].shape[3];
    tilingData.K = ctx.inputs[1].shape[1] * ctx.inputs[1].shape[2];
    
    int64_t TM = static_cast<int64_t>(tilingData.M);
    int64_t TN = 64; // 设定默认的 N 方向 Tiling 分块大小
    
    std::vector<int64_t> sizes = {TM, TN};
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_fp8,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmulA5_fp8",
        "matmulA5_fp8",
        "./operators/matmulA5_fp8/kernel/matmulA5_fp8.cpp",
        MK_KernelType::CUBE,
    }
);
