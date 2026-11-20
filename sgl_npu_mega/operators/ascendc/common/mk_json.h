/*
 * mk_json.h — minimal JSON reader for MK verification harnesses.
 *
 * Purpose: harnesses of the "frozen precision case JSON" mode
 * (tests/data/<op>_精度case.json) must read inputs, expected outputs and
 * comparison criteria from the frozen file at runtime. The repo has no JSON
 * dependency, so this header provides just enough parsing for that schema:
 * objects / arrays / strings / numbers / true / false / null, including
 * \uXXXX (BMP) escapes used by Chinese case ids and notes.
 *
 * Constraints (do not break):
 *  - compiled by ccec (-xcce) inside example harnesses: C++17, NO global
 *    constructors, no std::variant;
 *  - header-only, all symbols inline inside namespace mkjson;
 *  - include from an op harness as: #include "../common/mk_json.h"
 *    (examples/operators/common is not on the compiler include path).
 */
#ifndef MK_JSON_H
#define MK_JSON_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mkjson {

struct JsonValue {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type type = NUL;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj; // insertion order

    const JsonValue *find(const std::string &key) const {
        for (const auto &kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char *p = nullptr;

    void skipWs() {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    }

    bool parse(JsonValue &out) {
        skipWs();
        if (*p == '{') return parseObject(out);
        if (*p == '[') return parseArray(out);
        if (*p == '"') {
            out.type = JsonValue::STR;
            return parseString(out.str);
        }
        if (std::strncmp(p, "true", 4) == 0) {
            p += 4;
            out.type = JsonValue::BOOL;
            out.boolean = true;
            return true;
        }
        if (std::strncmp(p, "false", 5) == 0) {
            p += 5;
            out.type = JsonValue::BOOL;
            out.boolean = false;
            return true;
        }
        if (std::strncmp(p, "null", 4) == 0) {
            p += 4;
            out.type = JsonValue::NUL;
            return true;
        }
        char *end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p) return false;
        p = end;
        out.type = JsonValue::NUM;
        out.number = v;
        return true;
    }

    bool parseString(std::string &out) {
        if (*p != '"') return false;
        ++p;
        out.clear();
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                ++p;
                switch (*p) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'u': {
                        // \uXXXX, BMP only (case ids/notes are CJK BMP).
                        unsigned code = 0;
                        for (int i = 1; i <= 4; ++i) {
                            const char c = p[i];
                            code <<= 4;
                            if (c >= '0' && c <= '9') code |= (unsigned)(c - '0');
                            else if (c >= 'a' && c <= 'f') code |= (unsigned)(c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F') code |= (unsigned)(c - 'A' + 10);
                            else return false;
                        }
                        p += 4;
                        if (code < 0x80) {
                            out.push_back((char)code);
                        } else if (code < 0x800) {
                            out.push_back((char)(0xC0 | (code >> 6)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (code >> 12)));
                            out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        return false;
                }
                ++p;
            } else {
                out.push_back(*p);
                ++p;
            }
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }

    bool parseArray(JsonValue &out) {
        ++p; // '['
        out.type = JsonValue::ARR;
        skipWs();
        if (*p == ']') {
            ++p;
            return true;
        }
        while (true) {
            JsonValue v;
            if (!parse(v)) return false;
            out.arr.push_back(v);
            skipWs();
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == ']') {
                ++p;
                return true;
            }
            return false;
        }
    }

    bool parseObject(JsonValue &out) {
        ++p; // '{'
        out.type = JsonValue::OBJ;
        skipWs();
        if (*p == '}') {
            ++p;
            return true;
        }
        while (true) {
            skipWs();
            std::string key;
            if (!parseString(key)) return false;
            skipWs();
            if (*p != ':') return false;
            ++p;
            JsonValue v;
            if (!parse(v)) return false;
            out.obj.emplace_back(key, v);
            skipWs();
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == '}') {
                ++p;
                return true;
            }
            return false;
        }
    }
};

inline bool loadJsonFile(const std::string &path, JsonValue &root) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    JsonParser parser;
    parser.p = text.c_str();
    return parser.parse(root);
}

// Flatten nested numeric arrays in row-major order into `out`.
inline void flattenNumbers(const JsonValue &v, std::vector<double> &out) {
    if (v.type == JsonValue::ARR) {
        for (const auto &e : v.arr) flattenNumbers(e, out);
    } else if (v.type == JsonValue::NUM) {
        out.push_back(v.number);
    }
}

// Number of leaf elements of a nested numeric array (0 for non-arrays).
inline int64_t totalElements(const JsonValue &v) {
    if (v.type != JsonValue::ARR) return 0;
    int64_t n = 0;
    for (const auto &e : v.arr) {
        if (e.type == JsonValue::ARR) {
            n += totalElements(e);
        } else {
            ++n;
        }
    }
    return n;
}

// Find a case entry by id inside the top-level "cases" array; nullptr if absent.
inline const JsonValue *findCase(const JsonValue &doc, const std::string &caseId) {
    const JsonValue *cases = doc.find("cases");
    if (!cases || cases->type != JsonValue::ARR) return nullptr;
    for (const auto &e : cases->arr) {
        const JsonValue *idv = e.find("id");
        if (idv && idv->type == JsonValue::STR && idv->str == caseId) return &e;
    }
    return nullptr;
}

} // namespace mkjson

#endif // MK_JSON_H
