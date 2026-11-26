#ifndef MEGAKERNEL_REGISTER_MATMUL_ROPE_H
#define MEGAKERNEL_REGISTER_MATMUL_ROPE_H

#include "blade.h"

#include <cstdlib>
#include <cstring>

// Cast half first so the 4-arg matmul_rope convenience wrapper below can
// call ops::matmul_rope_cast.
MK_DECLARE_OP(matmul_rope_cast, 1);
MK_DECLARE_OP(matmul_rope, 1);
// Fine-grained single-op path: X is already BF16 (cast lives in q_b_proj).
MK_DECLARE_OP(matmul_rope_fine, 1);

namespace blade::ops {

// MK_MATMUL_ROPE_CAST_IN_PREV=1 selects the fine path: q_b_proj publishes
// BF16 (fixpipe cast) and matmul_rope_fine reads it directly — no
// matmul_rope_cast, no workSpace. Default / =0 keeps the dual-op form
// (matmul_rope_cast + fine-grained-dep matmul_rope) for FP32 X.
inline bool MkMatmulRopeCastInPrev() {
    const char *v = std::getenv("MK_MATMUL_ROPE_CAST_IN_PREV");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// 4-arg convenience matching the pre-split API and the Python capture
// shape. Dual path inserts matmul_rope_cast and feeds its workSpace into the
// 5-input matmul_rope schema. Fine path (CAST_IN_PREV=1 + BF16 X) calls
// matmul_rope_fine directly. Non-template so it wins overload resolution over
// the MK_DECLARE_OP variadic when exactly four GraphTensors are passed; the
// 5-arg form still goes through the variadic template.
inline auto matmul_rope(const GraphTensor &X, const GraphTensor &W,
    const GraphTensor &Sin, const GraphTensor &Cos) {
    // Fine path requires BF16 X (q_b out_dtype=1). FP32 X always takes the
    // dual-op path so Catlass q_b (hardcoded F32 out) keeps working.
    if (MkMatmulRopeCastInPrev() && X.desc().dtype == DType::BF16) {
        return matmul_rope_fine(X, W, Sin, Cos);
    }
    const GraphTensor workSpace = matmul_rope_cast(X, W);
    return blade::detail::callGraphTensorOp<blade::op_defs::matmul_rope::outputCount>(
        blade::op_defs::matmul_rope::type, blade::op_defs::matmul_rope::type,
        blade::OpAttributes{}, X, W, Sin, Cos, workSpace);
}

}  // namespace blade::ops

#endif // MEGAKERNEL_REGISTER_MATMUL_ROPE_H
