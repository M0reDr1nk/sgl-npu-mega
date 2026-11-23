/*
 * mk_verify_case.h — verification protocol helpers for MK example harnesses
 * (console/JSONL output that check_case_result.sh validates, plus the bf16
 * round-to-nearest-even bit conversion previously duplicated across
 * harnesses).
 *
 * The protocol rules have a single authority:
 *   skills/mk-operator-verifier/references/verification.md#协议语义
 * Do not restate or reinterpret them here; change them there and keep this
 * helper's output in sync.
 *
 * Constraints: ccec (-xcce) compatible — C++17, no global constructors,
 * header-only, inline symbols in namespace mkverify. Include from an op
 * harness as: #include "../common/mk_verify_case.h"
 */
#ifndef MK_VERIFY_CASE_H
#define MK_VERIFY_CASE_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mkverify {

// ---------------------------------------------------------------------------
// Case selection via MK_VERIFY_CASE
// ---------------------------------------------------------------------------
// ""            -> unset: run the full task list (same as __all__)
// "__all__"     -> run every case in the frozen manifest
// "__smoke__"   -> legacy smoke mode: run one case, print
//                  "Accuracy verification passed" on success
// "<case_id>"   -> run exactly that case; anything else must exit non-zero
inline std::string getVerifyCaseSelection() {
    const char *sel = std::getenv("MK_VERIFY_CASE");
    return sel ? std::string(sel) : std::string("__all__");
}

inline bool selectionIsAll(const std::string &sel) { return sel == "__all__" || sel.empty(); }
inline bool selectionIsSmoke(const std::string &sel) { return sel == "__smoke__"; }

// ---------------------------------------------------------------------------
// JSONL evidence (one JSON object per line, appended to $MK_VERIFY_RESULTS)
// ---------------------------------------------------------------------------
inline void appendJsonlLine(const char *path, const std::string &line) {
    if (!path) return;
    std::ofstream f(path, std::ios::app);
    f << line << "\n";
}

// Serialize input_spec exactly as the manifest generator does:
// {"shape":[...], "dtype":"...", "params":{...}} (params optional).
// Params use the frozen JSON "parameters" fields verbatim (integers only).
inline std::string inputSpecJson(const std::vector<int64_t> &shape, const std::string &dtype,
    const std::vector<std::pair<std::string, int64_t>> &params = {}) {
    std::ostringstream os;
    os << "{\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) os << ",";
        os << shape[i];
    }
    os << "],\"dtype\":\"" << dtype << "\"";
    if (!params.empty()) {
        os << ",\"params\":{";
        for (size_t i = 0; i < params.size(); ++i) {
            if (i) os << ",";
            os << "\"" << params[i].first << "\":" << params[i].second;
        }
        os << "}";
    }
    os << "}";
    return os.str();
}

// One per-case JSONL row. `extraJson` must be either empty or a sequence of
// ,"key":value fragments (used for outputs detail, messages, ...).
inline std::string resultJsonLine(const std::string &caseId, const char *kind,
    const std::string &inputSpec, bool passed, const std::string &errorType,
    const std::string &extraJson = "") {
    std::ostringstream os;
    os << "{\"case_id\":\"" << caseId << "\",\"kind\":\"" << kind << "\","
       << "\"input_spec\":" << inputSpec << ","
       << "\"status\":\"" << (passed ? "passed" : "failed") << "\","
       << "\"error_type\":" << (errorType.empty() ? "null" : "\"" + errorType + "\"")
       << extraJson << "}";
    return os.str();
}

// ---------------------------------------------------------------------------
// Console protocol lines
// ---------------------------------------------------------------------------
inline void printCasePass(const std::string &caseId) {
    std::cout << "MK_VERIFY_CASE " << caseId << " PASS" << std::endl;
}

inline void printAllCasesPass() {
    std::cout << "MK_VERIFY_ALL_CASES PASS" << std::endl;
}

inline void printAllCasesFail() {
    std::cout << "MK_VERIFY_ALL_CASES FAIL" << std::endl;
}

inline void printSmokePassed() {
    std::cout << "Accuracy verification passed" << std::endl;
}

// ---------------------------------------------------------------------------
// Dtype helpers
// ---------------------------------------------------------------------------
// float -> bf16 bits with round-to-nearest-even (exact for values that are
// already bf16-representable, which frozen case values are).
inline uint16_t floatToBf16Bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t lo = bits & 0x0000FFFFu;
    uint16_t raw = static_cast<uint16_t>(bits >> 16);
    if (lo > 0x8000u || (lo == 0x8000u && (raw & 1))) ++raw;
    return raw;
}

} // namespace mkverify

#endif // MK_VERIFY_CASE_H
