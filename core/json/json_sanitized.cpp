// SPDX-License-Identifier: AGPL-3.0-or-later

#include "json/json_sanitized.hpp"

#include <cctype>
#include <cmath>
#include <limits>

namespace mv::json {

namespace {

bool is_ident_continue(char c) noexcept {
    const auto uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) != 0 || c == '_' || c == '.';
}

// Checks whether a token starting at `pos` may begin a JSON value (start of buffer or preceded by
// whitespace, ':', ',', or '['). Prevents corrupting malformed numbers like `1e+Infinity`.
bool is_value_boundary_before(std::string_view s, size_t pos) noexcept {
    if (pos == 0) {
        return true;
    }
    const char prev = s[pos - 1];
    return prev == ' ' || prev == '\t' || prev == '\r' || prev == '\n' ||
           prev == ':' || prev == ',' || prev == '[';
}

bool match_token_at(std::string_view s, size_t pos, std::string_view token) noexcept {
    if (pos + token.size() > s.size()) {
        return false;
    }
    if (s.substr(pos, token.size()) != token) {
        return false;
    }
    const size_t after = pos + token.size();
    if (after < s.size() && is_ident_continue(s[after])) {
        return false;
    }
    return true;
}

} // namespace

SanitizedJsonText sanitize_lenient_json(std::string_view input) {
    // Strip optional UTF-8 BOM if present
    if (input.size() >= 3 &&
        static_cast<unsigned char>(input[0]) == 0xEF &&
        static_cast<unsigned char>(input[1]) == 0xBB &&
        static_cast<unsigned char>(input[2]) == 0xBF) {
        input.remove_prefix(3);
    }

    SanitizedJsonText out;
    out.text.reserve(input.size() + 32);

    bool in_string = false;
    size_t i = 0;
    const size_t n = input.size();

    while (i < n) {
        const char ch = input[i];
        if (in_string) {
            out.text.push_back(ch);
            if (ch == '\\' && i + 1 < n) {
                out.text.push_back(input[i + 1]);
                i += 2;
                continue;
            }
            if (ch == '"') {
                in_string = false;
            }
            ++i;
            continue;
        }

        if (ch == '"') {
            in_string = true;
            out.text.push_back(ch);
            ++i;
            continue;
        }

        if ((ch == 'I' || ch == 'N' || ch == '-' || ch == '+') &&
            is_value_boundary_before(input, i)) {
            if (match_token_at(input, i, "Infinity")) {
                out.text.append("\"Infinity\"");
                ++out.nonstandard_token_count;
                i += 8;
                continue;
            }
            if (match_token_at(input, i, "+Infinity")) {
                out.text.append("\"Infinity\"");
                ++out.nonstandard_token_count;
                i += 9;
                continue;
            }
            if (match_token_at(input, i, "-Infinity")) {
                out.text.append("\"-Infinity\"");
                ++out.nonstandard_token_count;
                i += 9;
                continue;
            }
            if (match_token_at(input, i, "NaN")) {
                out.text.append("\"NaN\"");
                ++out.nonstandard_token_count;
                i += 3;
                continue;
            }
            if (match_token_at(input, i, "+NaN") || match_token_at(input, i, "-NaN")) {
                out.text.append("\"NaN\"");
                ++out.nonstandard_token_count;
                i += 4;
                continue;
            }
        }

        out.text.push_back(ch);
        ++i;
    }

    return out;
}

Result<JsonDoc> parse_strict_json(std::string_view input) {
    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(
        const_cast<char*>(input.data()),
        input.size(),
        YYJSON_READ_NOFLAG,
        nullptr,
        &err
    );
    if (doc == nullptr) {
        const std::string msg = err.msg != nullptr ? err.msg : "unknown JSON syntax error";
        return Status::error(
            StatusCode::JsonError,
            "JSON parse error at byte " + std::to_string(err.pos) + ": " + msg
        );
    }
    return JsonDoc(doc);
}

Result<JsonDoc> parse_lenient_json(std::string_view input) {
    SanitizedJsonText sanitized = sanitize_lenient_json(input);
    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(
        sanitized.text.data(),
        sanitized.text.size(),
        YYJSON_READ_NOFLAG,
        nullptr,
        &err
    );
    if (doc == nullptr) {
        const std::string msg = err.msg != nullptr ? err.msg : "unknown JSON syntax error";
        return Status::error(
            StatusCode::JsonError,
            "Lenient JSON parse error at byte " + std::to_string(err.pos) + ": " + msg
        );
    }
    return JsonDoc(doc, std::move(sanitized.text), sanitized.nonstandard_token_count);
}

std::optional<double> get_number_or_inf_nan(yyjson_val* val) noexcept {
    if (val == nullptr) {
        return std::nullopt;
    }
    if (yyjson_is_num(val)) {
        return yyjson_get_num(val);
    }
    if (yyjson_is_str(val)) {
        const std::string_view sv(yyjson_get_str(val), yyjson_get_len(val));
        if (sv == "Infinity" || sv == "+Infinity") {
            return std::numeric_limits<double>::infinity();
        }
        if (sv == "-Infinity") {
            return -std::numeric_limits<double>::infinity();
        }
        if (sv == "NaN" || sv == "+NaN" || sv == "-NaN") {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
    return std::nullopt;
}

std::optional<int64_t> get_i64(yyjson_val* val) noexcept {
    if (val == nullptr) {
        return std::nullopt;
    }
    if (yyjson_is_sint(val)) {
        return yyjson_get_sint(val);
    }
    if (yyjson_is_uint(val)) {
        const uint64_t u = yyjson_get_uint(val);
        if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return static_cast<int64_t>(u);
        }
    }
    return std::nullopt;
}

std::optional<uint64_t> get_u64(yyjson_val* val) noexcept {
    if (val == nullptr) {
        return std::nullopt;
    }
    if (yyjson_is_uint(val)) {
        return yyjson_get_uint(val);
    }
    if (yyjson_is_sint(val)) {
        const int64_t s = yyjson_get_sint(val);
        if (s >= 0) {
            return static_cast<uint64_t>(s);
        }
    }
    return std::nullopt;
}

std::optional<std::string_view> get_str(yyjson_val* val) noexcept {
    if (val == nullptr || !yyjson_is_str(val)) {
        return std::nullopt;
    }
    return std::string_view(yyjson_get_str(val), yyjson_get_len(val));
}

} // namespace mv::json
