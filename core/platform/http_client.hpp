// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mv::platform {

struct HttpHeader {
    std::string name;
    std::string value;
};

struct HttpResponse {
    int status_code = 0;
    std::vector<HttpHeader> headers;
    std::vector<std::byte> body;

    // Case-insensitive lookup of resolved response headers.
    [[nodiscard]] std::optional<std::string_view> header(std::string_view key) const noexcept;
};

// Narrow, TLS-backend-agnostic HTTP/HTTPS client supporting byte-range requests.
// Phase 1: WinHTTP on Windows 11 (zero external dependencies).
// Future phases: libcurl (Linux), NSURLSession (macOS), OkHttp/JNI (Android).
class HttpRangeClient {
public:
    static constexpr uint64_t kDefaultMaxResponseBytes = 64ULL * 1024ULL * 1024ULL;

    virtual ~HttpRangeClient() = default;

    [[nodiscard]] virtual Result<HttpResponse> get(
        std::string_view url,
        const std::vector<HttpHeader>& headers = {},
        uint64_t max_response_bytes = kDefaultMaxResponseBytes
    ) = 0;

    [[nodiscard]] virtual Result<HttpResponse> get_range(
        std::string_view url,
        uint64_t start_byte,
        uint64_t end_byte_inclusive,
        const std::vector<HttpHeader>& headers = {},
        uint64_t max_response_bytes = 0
    ) = 0;
};

// Create the platform's native HTTPS client.
[[nodiscard]] Result<std::unique_ptr<HttpRangeClient>> create_default_http_client();

// Read an environment variable as UTF-8 (used only for optional HF_TOKEN lookup when inspecting HF repos).
[[nodiscard]] std::optional<std::string> get_env_utf8(std::string_view utf8_name);

} // namespace mv::platform
