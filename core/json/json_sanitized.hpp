// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"
#include "yyjson.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace mv::json {

struct SanitizedJsonText {
    std::string text;
    size_t nonstandard_token_count = 0;
};

// Lightweight O(N) string-aware lexer pre-pass that converts Python/HF non-standard
// bare tokens (`Infinity`, `+Infinity`, `-Infinity`, `NaN`, `+NaN`, `-NaN`, e.g. from
// Hugging Face Mamba2Config `"time_step_limit": [0.0, Infinity]`) into strict RFC 8259
// string tokens (`"Infinity"`, `"-Infinity"`, `"NaN"`), while leaving all characters
// inside quoted JSON strings untouched.
[[nodiscard]] SanitizedJsonText sanitize_lenient_json(std::string_view input);

// RAII wrapper around immutable yyjson_doc.
class JsonDoc {
public:
    JsonDoc() noexcept = default;
    explicit JsonDoc(yyjson_doc* doc, std::string sanitized_source = {}, size_t replaced_tokens = 0) noexcept
        : doc_(doc),
          sanitized_source_(std::move(sanitized_source)),
          replaced_tokens_(replaced_tokens) {}

    ~JsonDoc() {
        if (doc_ != nullptr) {
            yyjson_doc_free(doc_);
            doc_ = nullptr;
        }
    }

    JsonDoc(const JsonDoc&) = delete;
    JsonDoc& operator=(const JsonDoc&) = delete;

    JsonDoc(JsonDoc&& other) noexcept
        : doc_(other.doc_),
          sanitized_source_(std::move(other.sanitized_source_)),
          replaced_tokens_(other.replaced_tokens_) {
        other.doc_ = nullptr;
        other.replaced_tokens_ = 0;
    }

    JsonDoc& operator=(JsonDoc&& other) noexcept {
        if (this != &other) {
            if (doc_ != nullptr) {
                yyjson_doc_free(doc_);
            }
            doc_ = other.doc_;
            sanitized_source_ = std::move(other.sanitized_source_);
            replaced_tokens_ = other.replaced_tokens_;
            other.doc_ = nullptr;
            other.replaced_tokens_ = 0;
        }
        return *this;
    }

    [[nodiscard]] yyjson_val* root() const noexcept {
        return doc_ != nullptr ? yyjson_doc_get_root(doc_) : nullptr;
    }
    [[nodiscard]] const std::string& sanitized_text() const noexcept { return sanitized_source_; }
    [[nodiscard]] size_t nonstandard_token_count() const noexcept { return replaced_tokens_; }
    [[nodiscard]] bool had_nonstandard_tokens() const noexcept { return replaced_tokens_ > 0; }

private:
    yyjson_doc* doc_ = nullptr;
    std::string sanitized_source_;
    size_t replaced_tokens_ = 0;
};

// Parse strict RFC 8259 JSON directly without copying (used for SafeTensors headers).
[[nodiscard]] Result<JsonDoc> parse_strict_json(std::string_view input);

// Run the lenient pre-pass sanitizer and parse with strict RFC 8259 yyjson (used for config.json).
[[nodiscard]] Result<JsonDoc> parse_lenient_json(std::string_view input);

// Value extraction helpers (including recovering +/-infinity and NaN from sanitized tokens).
[[nodiscard]] std::optional<double> get_number_or_inf_nan(yyjson_val* val) noexcept;
[[nodiscard]] std::optional<int64_t> get_i64(yyjson_val* val) noexcept;
[[nodiscard]] std::optional<uint64_t> get_u64(yyjson_val* val) noexcept;
[[nodiscard]] std::optional<std::string_view> get_str(yyjson_val* val) noexcept;

} // namespace mv::json
