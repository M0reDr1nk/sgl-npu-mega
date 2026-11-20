#pragma once

#include "reference/task.hpp"
#include "../../common/mk_verify_case.h"
#include "../../common/mk_case_plan.h"

namespace qsfa_verify {

struct Case {
    mk_task::CaseSpec reference;
    unsigned headTileCap;

    std::string id() const { return reference.name + ".tile" + std::to_string(headTileCap); }
};

// Shapes, encodings, input construction, Golden and tolerances all come from
// the frozen task. This layer only enumerates the three agreed A/B settings.
inline std::vector<Case> cases()
{
    std::vector<Case> result;
    for (const auto &spec : mk_task::GetCases())
        for (unsigned cap : {0U, 2U, 4U}) result.push_back({spec, cap});
    return result;
}

inline std::string keyDtype(uint32_t dtype)
{
    switch (dtype) {
    case Mega::QSFA_DTYPE_INT8: return "int8";
    case Mega::QSFA_DTYPE_FLOAT8_E4M3FN: return "float8_e4m3fn";
    case Mega::QSFA_DTYPE_HIFLOAT8: return "hifloat8";
    default: throw std::runtime_error("unknown frozen KV dtype");
    }
}

inline std::string inputSpec(const Case &item)
{
    const auto &spec = item.reference;
    std::string out = mkverify::inputSpecJson(
        {spec.batch, spec.qSeq, spec.heads, mk_task::Q_DIM},
        spec.queryDtype == Mega::QSFA_DTYPE_BFLOAT16 ? "bfloat16" : "float16");
    out.pop_back();
    out += ",\"key_dtype\":" + mkverify::quoteJson(keyDtype(spec.keyDtype));
    out += ",\"key_capacity\":" + std::to_string(spec.kvCapacity);
    out += ",\"sparse_count\":" + std::to_string(spec.sparseCount);
    out += ",\"key_layout\":" + mkverify::quoteJson(spec.keyLayout);
    out += ",\"sparse_mode\":" + std::to_string(spec.sparseMode);
    out += ",\"head_tile_cap\":" + std::to_string(item.headTileCap) + '}';
    return out;
}

inline void listCases()
{
    std::cout << '[';
    bool first = true;
    for (const auto &item : cases()) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << "{\"case_id\":" << mkverify::quoteJson(item.id())
                  << ",\"reference_case_id\":" << mkverify::quoteJson(item.reference.name)
                  << ",\"kind\":\"operator\",\"input_spec\":" << inputSpec(item) << '}';
    }
    std::cout << "]\n";
}

} // namespace qsfa_verify
