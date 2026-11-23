#ifndef MK_CASE_PLAN_H
#define MK_CASE_PLAN_H

#include "mk_json.h"

#include <cmath>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mkverify {

struct PlannedCase {
    std::string id;
    std::string kind;
    const mkjson::JsonValue *source = nullptr;
    std::string inputSpec;
};

inline std::string quoteJson(const std::string &s) {
    const char *hex = "0123456789abcdef";
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + '"';
}

inline bool renderJson(const mkjson::JsonValue &v, std::string &out) {
    switch (v.type) {
        case mkjson::JsonValue::NUL: out += "null"; return true;
        case mkjson::JsonValue::BOOL: out += v.boolean ? "true" : "false"; return true;
        case mkjson::JsonValue::NUM: {
            if (!std::isfinite(v.number)) return false;
            std::ostringstream os;
            os << std::setprecision(std::numeric_limits<double>::max_digits10) << v.number;
            out += os.str();
            return true;
        }
        case mkjson::JsonValue::STR: out += quoteJson(v.str); return true;
        case mkjson::JsonValue::ARR:
            out += '[';
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ',';
                if (!renderJson(v.arr[i], out)) return false;
            }
            out += ']';
            return true;
        case mkjson::JsonValue::OBJ:
            out += '{';
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ',';
                out += quoteJson(v.obj[i].first) + ':';
                if (!renderJson(v.obj[i].second, out)) return false;
            }
            out += '}';
            return true;
    }
    return false;
}

inline bool validTensor(const mkjson::JsonValue &v, int64_t *count = nullptr) {
    const auto *shape = v.find("shape");
    const auto *dtype = v.find("dtype");
    // rank-0 (scalar) tensors have an empty shape list and are valid: numel is 1
    // (consistent with gen_case_manifest.py's valid_tensor_description)
    if (!shape || shape->type != mkjson::JsonValue::ARR ||
        !dtype || dtype->type != mkjson::JsonValue::STR || dtype->str.empty()) return false;
    int64_t product = 1;
    for (const auto &dim : shape->arr) {
        if (dim.type != mkjson::JsonValue::NUM || !std::isfinite(dim.number) ||
            dim.number < 0 || std::floor(dim.number) != dim.number ||
            dim.number > static_cast<double>(std::numeric_limits<int64_t>::max())) return false;
        const int64_t n = static_cast<int64_t>(dim.number);
        if (n && product > std::numeric_limits<int64_t>::max() / n) return false;
        product *= n;
    }
    if (count) *count = product;
    return true;
}

inline bool countNumeric(const mkjson::JsonValue &v, int64_t &count) {
    if (v.type == mkjson::JsonValue::ARR) {
        for (const auto &item : v.arr) if (!countNumeric(item, count)) return false;
        return true;
    }
    if (v.type != mkjson::JsonValue::NUM || !std::isfinite(v.number) ||
        count == std::numeric_limits<int64_t>::max()) return false;
    ++count;
    return true;
}

inline bool truthy(const mkjson::JsonValue &v) {
    switch (v.type) {
        case mkjson::JsonValue::NUL: return false;
        case mkjson::JsonValue::BOOL: return v.boolean;
        case mkjson::JsonValue::NUM: return v.number != 0;
        case mkjson::JsonValue::STR: return !v.str.empty();
        case mkjson::JsonValue::ARR: return !v.arr.empty();
        case mkjson::JsonValue::OBJ: return !v.obj.empty();
    }
    return false;
}

inline bool hasNonspace(const std::string &s) {
    for (unsigned char c : s) if (!std::isspace(c)) return true;
    return false;
}

inline bool verifiableCase(const mkjson::JsonValue &c) {
    const auto *flag = c.find("full_precision_validation");
    if (flag && flag->type == mkjson::JsonValue::BOOL && !flag->boolean) return false;
    const auto *outputs = c.find("expected_outputs");
    const auto *comparison = c.find("comparison");
    if (!outputs || outputs->type != mkjson::JsonValue::OBJ || outputs->obj.empty() ||
        !comparison || comparison->type != mkjson::JsonValue::OBJ) return false;
    for (const auto &kv : outputs->obj) {
        int64_t required = 0;
        if (!validTensor(kv.second, &required)) return false;
        const auto *criterion = comparison->find(kv.first);
        if (!criterion || !truthy(*criterion)) return false;
        const auto *values = kv.second.find("values");
        if (values && values->type != mkjson::JsonValue::NUL) {
            int64_t actual = 0;
            if (!countNumeric(*values, actual) || actual != required) return false;
        } else {
            const auto *generator = kv.second.find("value_generator");
            if (!generator || generator->type != mkjson::JsonValue::OBJ) return false;
            const auto *language = generator->find("language");
            const auto *rule = generator->find("rule");
            if (!language || language->type != mkjson::JsonValue::STR || language->str.empty() ||
                !rule || rule->type != mkjson::JsonValue::STR || !hasNonspace(rule->str)) return false;
        }
    }
    return true;
}

inline bool validCaseId(const std::string &id) {
    if (id.empty()) return false;
    for (size_t i = 0; i < id.size(); ++i) {
        const char c = id[i];
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9');
        if (!alnum && !(i && (c == '_' || c == '.' || c == '-'))) return false;
    }
    return true;
}

inline bool inputSpecFromCase(const mkjson::JsonValue &c, const std::string &primary,
                             std::string &out, std::string &error) {
    const auto *inputs = c.find("inputs");
    if (!inputs || inputs->type != mkjson::JsonValue::OBJ || inputs->obj.empty()) {
        error = "case has no inputs"; return false;
    }
    const auto *tensor = primary.empty() ? &inputs->obj.front().second : inputs->find(primary);
    if (!tensor || !validTensor(*tensor)) { error = "primary input has invalid shape/dtype"; return false; }
    const auto *shape = tensor->find("shape");
    const auto *dtype = tensor->find("dtype");
    out = "{\"shape\":";
    if (!renderJson(*shape, out)) { error = "invalid shape JSON"; return false; }
    out += ",\"dtype\":";
    if (!renderJson(*dtype, out)) { error = "invalid dtype JSON"; return false; }
    const auto *params = c.find("parameters");
    if (params && params->type == mkjson::JsonValue::OBJ && !params->obj.empty()) {
        out += ",\"params\":";
        if (!renderJson(*params, out)) { error = "invalid parameters JSON"; return false; }
    }
    out += '}';
    return true;
}

inline bool collectCasePlan(const mkjson::JsonValue &doc, bool graph,
                            std::vector<PlannedCase> &out, std::string &error,
                            const std::string &primary = "") {
    const auto *cases = doc.find("cases");
    if (!cases || cases->type != mkjson::JsonValue::ARR || cases->arr.empty()) {
        error = "precision JSON has no cases"; return false;
    }
    std::set<std::string> rawIds, plannedIds;
    for (const auto &c : cases->arr) {
        const auto *id = c.find("id");
        if (!id || id->type != mkjson::JsonValue::STR || !validCaseId(id->str) ||
            !rawIds.insert(id->str).second) { error = "invalid or duplicate case id"; return false; }
        if (!verifiableCase(c)) continue;
        std::string spec;
        if (!inputSpecFromCase(c, primary, spec, error)) return false;
        out.push_back({id->str, "operator", &c, spec});
        plannedIds.insert(id->str);
        if (graph) {
            out.push_back({id->str + "_graph", "graph", &c, spec});
            plannedIds.insert(id->str + "_graph");
        }
    }
    if (out.empty()) { error = "no fully verifiable cases"; return false; }
    if (plannedIds.size() != out.size()) { error = "graph case id collision"; return false; }
    return true;
}

} // namespace mkverify

#endif // MK_CASE_PLAN_H
