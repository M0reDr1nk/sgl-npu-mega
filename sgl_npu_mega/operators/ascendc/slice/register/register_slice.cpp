#include "register_slice.h"
#include "op_host/slice_tiling.h"
#include "blade.h"

namespace mk::operators {

using namespace blade;

blade::SchemaBuilder defineSliceSchema() {
    using namespace blade;
    auto op = schemaBuilder("slice")
        .inputs("x")
        .outputs("y1", "y2");

    op.output("y1")
        .like(op.input("x"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("x", 0),
            attr("split_len1")
        });

    op.output("y2")
        .like(op.input("x"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("x", 0),
            attr("split_len2")
        });

    op.outputTile("y1")
        .tileDims("m", "n")
        .reads("x", { axismap::all(), axismap::all() });

    op.outputTile("y2")
        .tileDims("m", "n")
        .reads("x", { axismap::all(), axismap::all() });

    return op;
}

std::vector<blade::TileSize> SliceTilingFunc(
    const OpTilingContext &ctx, SliceTilingData &t)
{
    const auto &xShape = ctx.inputs[0].shape;
    uint32_t totalRows  = static_cast<uint32_t>(xShape[0]);
    uint32_t xColStride = static_cast<uint32_t>(xShape[1]);

    // 从 attrs 读取切分长度
    uint32_t splitLen1 = static_cast<uint32_t>(ctx.attrs.get<int64_t>("split_len1", 128));
    uint32_t splitLen2 = static_cast<uint32_t>(ctx.attrs.get<int64_t>("split_len2", 32));

    // 检查合法性
    if (splitLen1 + splitLen2 != xColStride) {
        throw std::runtime_error("slice: split_len1 + split_len2 must equal xColStride");
    }

    uint32_t maxCore = 24;
    uint32_t numCore = (totalRows < maxCore) ? totalRows : maxCore;
    uint32_t blockRows = (totalRows + numCore - 1) / numCore;

    t.totalRows    = totalRows;
    t.xColStride   = xColStride;
    t.blockRows    = blockRows;
    t.splitLen1    = splitLen1;
    t.splitLen2    = splitLen2;

    // 数据类型
    DType dtype = ctx.inputs[0].dtype;
    if (dtype == DType::F32) {
        t.dtypeKey = 1;
    } else if (dtype == DType::BF16 || dtype == DType::FP16) {
        t.dtypeKey = 2;
    } else {
        t.dtypeKey = 3;
    }

    return {
        TileSize{"y1", std::vector<int64_t>{
            static_cast<int64_t>(blockRows),
            static_cast<int64_t>(splitLen1)
        }},
        TileSize{"y2", std::vector<int64_t>{
            static_cast<int64_t>(blockRows),
            static_cast<int64_t>(splitLen2)
        }}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(slice,
    mk::operators::SliceTilingData,
    mk::operators::defineSliceSchema,
    mk::operators::SliceTilingFunc,
    {
        "slice",
        "slice",
        "./operators/slice/op_kernel/slice.cpp",
        blade::TileOpTypeVector,
    });