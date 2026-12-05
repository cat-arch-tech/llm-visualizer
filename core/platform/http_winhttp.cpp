// SPDX-License-Identifier: AGPL-3.0-or-later

#include "platform/http_client.hpp"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace mv::platform {

namespace {

struct WinHttpHandle {
    HINTERNET handle = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET h) : handle(h) {}
    ~WinHttpHandle() {
        if (handle != nullptr) {
            WinHttpCloseHandle(handle);
            handle = nullptr;
        }
    }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    WinHttpHandle(WinHttpHandle&& o) noexcept : handle(o.handle) { o.handle = nullptr; }
    operator HINTERNET() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }
};

Result<std::wstring> to_wide(std::string_view utf8) {
    if (utf8.empty()) {
        return std::wstring{};
    }
    const int n = MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0
    );
    if (n <= 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid UTF-8 string in HTTP client");
    }
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), n);
    return out;
}

std::string to_utf8(std::wstring_view wide) {
    if (wide.empty()) {
        return {};
    }
    const int n = WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr
    );
    if (n <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr
    );
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && (sv[start] == ' ' || sv[start] == '\t' || sv[start] == '\r' || sv[start] == '\n')) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && (sv[end - 1] == ' ' || sv[end - 1] == '\t' || sv[end - 1] == '\r' || sv[end - 1] == '\n')) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

struct ParsedUrl {
    bool is_https = true;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTPS_PORT;
    std::wstring host_w;
    std::string host_utf8;
    std::wstring path_and_query_w;
};

Result<ParsedUrl> crack_url(std::string_view url) {
    auto wide_res = to_wide(url);
    if (!wide_res) {
        return wide_res.status();
    }
    const std::wstring& wurl = wide_res.value();

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = static_cast<DWORD>(-1);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);

    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Invalid URL '" + std::string(url) + "' (WinHTTP error " +
                std::to_string(GetLastError()) + ")"
        );
    }
    if (uc.nScheme != INTERNET_SCHEME_HTTPS && uc.nScheme != INTERNET_SCHEME_HTTP) {
        return Status::error(StatusCode::InvalidArgument, "Unsupported URL scheme in: " + std::string(url));
    }

    ParsedUrl parsed;
    parsed.is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    parsed.port = uc.nPort;
    parsed.host_w.assign(uc.lpszHostName, uc.dwHostNameLength);
    parsed.host_utf8 = to_utf8(parsed.host_w);

    if (uc.dwUrlPathLength > 0) {
        parsed.path_and_query_w.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    } else {
        parsed.path_and_query_w = L"/";
    }
    if (uc.dwExtraInfoLength > 0) {
        parsed.path_and_query_w.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    return parsed;
}

std::string resolve_redirect_url(const ParsedUrl& base, std::string_view location) {
    if (location.starts_with("https://") || location.starts_with("http://")) {
        return std::string(location);
    }
    const std::string scheme = base.is_https ? "https://" : "http://";
    if (location.starts_with("//")) {
        return scheme + std::string(location.substr(2));
    }
    const bool default_port = (base.is_https && base.port == INTERNET_DEFAULT_HTTPS_PORT) ||
                              (!base.is_https && base.port == INTERNET_DEFAULT_HTTP_PORT);
    const std::string authority =
        default_port ? base.host_utf8 : (base.host_utf8 + ":" + std::to_string(base.port));

    if (!location.empty() && location.front() == '/') {
        return scheme + authority + std::string(location);
    }
    // Resolve relative path against current request directory
    std::string base_path = to_utf8(base.path_and_query_w);
    if (const size_t q = base_path.find('?'); q != std::string::npos) {
        base_path.resize(q);
    }
    const size_t last_slash = base_path.rfind('/');
    const std::string dir = (last_slash == std::string::npos)
                                ? std::string("/")
                                : base_path.substr(0, last_slash + 1);
    return scheme + authority + dir + std::string(location);
}

bool contains_crlf(std::string_view sv) noexcept {
    return sv.find('\r') != std::string_view::npos || sv.find('\n') != std::string_view::npos;
}

bool is_loopback_host(std::string_view host) noexcept {
    return iequals_ascii(host, "localhost") || host == "127.0.0.1" || host == "::1" ||
           host == "[::1]" || host.starts_with("127.");
}

bool is_link_local_or_unspecified_host(std::string_view host) noexcept {
    return host.starts_with("169.254.") || host == "0.0.0.0" ||
           iequals_ascii(host, "[::]") || host == "::" ||
           iequals_ascii(host, "fe80:") || host.starts_with("[fe80:");
}

std::vector<HttpHeader> parse_raw_headers(const std::wstring& raw_headers_w) {
    std::vector<HttpHeader> result;
    const std::string raw = to_utf8(raw_headers_w);
    size_t pos = 0;
    bool first_status_line = true;
    while (pos < raw.size()) {
        size_t eol = raw.find("\r\n", pos);
        if (eol == std::string::npos) {
            eol = raw.size();
        }
        const std::string_view line(raw.data() + pos, eol - pos);
        pos = eol + 2;
        if (line.empty()) {
            continue;
        }
        if (first_status_line && line.starts_with("HTTP/")) {
            first_status_line = false;
            continue;
        }
        first_status_line = false;
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        result.push_back(HttpHeader{
            trim_ascii(line.substr(0, colon)),
            trim_ascii(line.substr(colon + 1))
        });
    }
    return result;
}

class WinHttpRangeClient final : public HttpRangeClient {
public:
    explicit WinHttpRangeClient(WinHttpHandle session)
        : session_(std::move(session)) {}

    Result<HttpResponse> get(
        std::string_view url,
        const std::vector<HttpHeader>& headers,
        uint64_t max_response_bytes
    ) override {
        return execute_with_redirects(url, headers, max_response_bytes);
    }

    Result<HttpResponse> get_range(
        std::string_view url,
        uint64_t start_byte,
        uint64_t end_byte_inclusive,
        const std::vector<HttpHeader>& headers,
        uint64_t max_response_bytes
    ) override {
        if (end_byte_inclusive < start_byte) {
            return Status::error(StatusCode::InvalidArgument, "Invalid HTTP byte range (end < start)");
        }
        const uint64_t requested_len = (end_byte_inclusive - start_byte) + 1ULL;
        const uint64_t cap = max_response_bytes > 0 ? max_response_bytes : requested_len;
        std::vector<HttpHeader> merged = headers;
        merged.push_back(HttpHeader{
            "Range",
            "bytes=" + std::to_string(start_byte) + "-" + std::to_string(end_byte_inclusive)
        });
        return execute_with_redirects(url, merged, cap);
    }

private:
    Result<HttpResponse> execute_with_redirects(
        std::string_view initial_url,
        const std::vector<HttpHeader>& initial_headers,
        uint64_t max_response_bytes
    ) {
        // Reject CRLF header injection upfront
        bool has_auth_header = false;
        for (const auto& h : initial_headers) {
            if (contains_crlf(h.name) || contains_crlf(h.value)) {
                return Status::error(
                    StatusCode::InvalidArgument,
                    "HTTP header contains illegal CR/LF characters"
                );
            }
            if (iequals_ascii(h.name, "Authorization")) {
                has_auth_header = true;
            }
        }

        std::string current_url(initial_url);
        auto first_url_res = crack_url(current_url);
        if (!first_url_res) {
            return first_url_res.status();
        }
        const bool origin_is_https = first_url_res.value().is_https;
        const std::string origin_host = first_url_res.value().host_utf8;
        const INTERNET_PORT origin_port = first_url_res.value().port;

        if (has_auth_header && !origin_is_https && !is_loopback_host(origin_host)) {
            return Status::error(
                StatusCode::HttpError,
                "Refusing to send Authorization token over plaintext HTTP to non-loopback host"
            );
        }

        constexpr int kMaxRedirects = 10;
        for (int hop = 0; hop <= kMaxRedirects; ++hop) {
            auto parsed_res = crack_url(current_url);
            if (!parsed_res) {
                return parsed_res.status();
            }
            const ParsedUrl& parsed = parsed_res.value();

            if (origin_is_https && !parsed.is_https) {
                return Status::error(
                    StatusCode::HttpError,
                    "Refusing HTTPS to HTTP downgrade redirect to '" + parsed.host_utf8 + "'"
                );
            }

            if (hop > 0 && !is_loopback_host(origin_host) &&
                (is_loopback_host(parsed.host_utf8) ||
                 is_link_local_or_unspecified_host(parsed.host_utf8))) {
                return Status::error(
                    StatusCode::HttpError,
                    "Refusing redirect from public origin to loopback/link-local host '" +
                        parsed.host_utf8 + "'"
                );
            }

            WinHttpHandle connect(WinHttpConnect(
                session_,
                parsed.host_w.c_str(),
                parsed.port,
                0
            ));
            if (!connect) {
                return Status::error(
                    StatusCode::HttpError,
                    "WinHttpConnect failed for host '" + parsed.host_utf8 + "' (error " +
                        std::to_string(GetLastError()) + ")"
                );
            }

            const DWORD req_flags = parsed.is_https ? WINHTTP_FLAG_SECURE : 0;
            WinHttpHandle request(WinHttpOpenRequest(
                connect,
                L"GET",
                parsed.path_and_query_w.c_str(),
                nullptr,
                WINHTTP_NO_REFERER,
                WINHTTP_DEFAULT_ACCEPT_TYPES,
                req_flags
            ));
            if (!request) {
                return Status::error(
                    StatusCode::HttpError,
                    "WinHttpOpenRequest failed (error " + std::to_string(GetLastError()) + ")"
                );
            }

            // Disable automatic redirect so we preserve Range headers and strip Authorization
            // when redirecting from huggingface.co to external CDN/S3/XetHub hosts.
            DWORD redirect_policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
            WinHttpSetOption(
                request,
                WINHTTP_OPTION_REDIRECT_POLICY,
                &redirect_policy,
                sizeof(redirect_policy)
            );

            const bool same_origin = (parsed.is_https == origin_is_https) &&
                                     (parsed.port == origin_port) &&
                                     iequals_ascii(parsed.host_utf8, origin_host);
            std::string header_block;
            for (const auto& h : initial_headers) {
                if (!same_origin && iequals_ascii(h.name, "Authorization")) {
                    continue;
                }
                header_block += h.name;
                header_block += ": ";
                header_block += h.value;
                header_block += "\r\n";
            }

            auto header_block_w = to_wide(header_block);
            if (!header_block_w) {
                return header_block_w.status();
            }

            const LPCWSTR hdr_ptr = header_block_w.value().empty()
                                        ? WINHTTP_NO_ADDITIONAL_HEADERS
                                        : header_block_w.value().c_str();
            const DWORD hdr_len = header_block_w.value().empty()
                                      ? 0
                                      : static_cast<DWORD>(header_block_w.value().size());

            if (!WinHttpSendRequest(
                    request, hdr_ptr, hdr_len, WINHTTP_NO_REQUEST_DATA, 0, 0, 0
                )) {
                return Status::error(
                    StatusCode::HttpError,
                    "WinHttpSendRequest failed for '" + current_url + "' (error " +
                        std::to_string(GetLastError()) + ")"
                );
            }

            if (!WinHttpReceiveResponse(request, nullptr)) {
                return Status::error(
                    StatusCode::HttpError,
                    "WinHttpReceiveResponse failed for '" + current_url + "' (error " +
                        std::to_string(GetLastError()) + ")"
                );
            }

            DWORD status_code = 0;
            DWORD status_size = sizeof(status_code);
            if (!WinHttpQueryHeaders(
                    request,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    WINHTTP_HEADER_NAME_BY_INDEX,
                    &status_code,
                    &status_size,
                    WINHTTP_NO_HEADER_INDEX
                )) {
                return Status::error(StatusCode::HttpError, "WinHttpQueryHeaders(status) failed");
            }

            DWORD raw_hdr_bytes = 0;
            WinHttpQueryHeaders(
                request,
                WINHTTP_QUERY_RAW_HEADERS_CRLF,
                WINHTTP_HEADER_NAME_BY_INDEX,
                WINHTTP_NO_OUTPUT_BUFFER,
                &raw_hdr_bytes,
                WINHTTP_NO_HEADER_INDEX
            );
            std::wstring raw_headers_w;
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && raw_hdr_bytes >= sizeof(wchar_t)) {
                raw_headers_w.resize(raw_hdr_bytes / sizeof(wchar_t));
                if (WinHttpQueryHeaders(
                        request,
                        WINHTTP_QUERY_RAW_HEADERS_CRLF,
                        WINHTTP_HEADER_NAME_BY_INDEX,
                        raw_headers_w.data(),
                        &raw_hdr_bytes,
                        WINHTTP_NO_HEADER_INDEX
                    )) {
                    if (!raw_headers_w.empty() && raw_headers_w.back() == L'\0') {
                        raw_headers_w.pop_back();
                    }
                }
            }

            HttpResponse resp;
            resp.status_code = static_cast<int>(status_code);
            resp.headers = parse_raw_headers(raw_headers_w);

            if (resp.status_code == 301 || resp.status_code == 302 ||
                resp.status_code == 303 || resp.status_code == 307 ||
                resp.status_code == 308) {
                const auto loc = resp.header("Location");
                if (!loc || loc->empty()) {
                    return Status::error(StatusCode::HttpError, "HTTP redirect missing Location header");
                }
                current_url = resolve_redirect_url(parsed, *loc);
                continue;
            }

            // Read response body bytes with strict upper bound to prevent OOM / weight downloads
            const uint64_t body_limit =
                max_response_bytes > 0 ? max_response_bytes : kDefaultMaxResponseBytes;
            for (;;) {
                DWORD avail = 0;
                if (!WinHttpQueryDataAvailable(request, &avail)) {
                    return Status::error(
                        StatusCode::HttpError,
                        "WinHttpQueryDataAvailable failed (error " +
                            std::to_string(GetLastError()) + ")"
                    );
                }
                if (avail == 0) {
                    break;
                }
                const size_t old_size = resp.body.size();
                if (static_cast<uint64_t>(old_size) + static_cast<uint64_t>(avail) > body_limit) {
                    return Status::error(
                        StatusCode::HttpError,
                        "HTTP response body exceeded safety cap of " +
                            std::to_string(body_limit) + " bytes for '" + current_url + "'"
                    );
                }
                resp.body.resize(old_size + avail);
                DWORD downloaded = 0;
                if (!WinHttpReadData(request, resp.body.data() + old_size, avail, &downloaded)) {
                    return Status::error(
                        StatusCode::HttpError,
                        "WinHttpReadData failed (error " + std::to_string(GetLastError()) + ")"
                    );
                }
                resp.body.resize(old_size + downloaded);
            }

            return resp;
        }

        return Status::error(StatusCode::HttpError, "Too many HTTP redirects (> 10)");
    }

    WinHttpHandle session_;
};

} // namespace

Result<std::unique_ptr<HttpRangeClient>> create_default_http_client() {
    WinHttpHandle session(WinHttpOpen(
        L"modelviz/0.1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
    ));
    if (!session) {
        return Status::error(
            StatusCode::HttpError,
            "WinHttpOpen failed (error " + std::to_string(GetLastError()) + ")"
        );
    }

    // Enforce modern TLS 1.2 + TLS 1.3 and sane timeouts
    DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols));
    WinHttpSetTimeouts(session, 10000, 15000, 15000, 30000);

    return std::unique_ptr<HttpRangeClient>(new WinHttpRangeClient(std::move(session)));
}

std::optional<std::string> get_env_utf8(std::string_view utf8_name) {
    auto wname_res = to_wide(utf8_name);
    if (!wname_res) {
        return std::nullopt;
    }
    wchar_t* val = nullptr;
    size_t len = 0;
    if (_wdupenv_s(&val, &len, wname_res.value().c_str()) != 0 || val == nullptr) {
        return std::nullopt;
    }
    std::wstring wval(val);
    std::free(val);
    if (wval.empty()) {
        return std::nullopt;
    }
    return to_utf8(wval);
}

} // namespace mv::platform
