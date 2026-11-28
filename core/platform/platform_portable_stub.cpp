// SPDX-License-Identifier: AGPL-3.0-or-later

#include "platform/file_source.hpp"
#include "platform/http_client.hpp"
#include "common/endian.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unistd.h>

namespace mv::platform {

Result<std::unique_ptr<RandomAccessSource>> open_file_utf8(
    std::string_view utf8_path,
    FileBackendPreference /*backend*/
) {
    // Phase 4 adds POSIX mmap (file_source_posix.cpp); portable stdio fallback works everywhere.
    return open_file_stdio_utf8(utf8_path);
}

Result<std::unique_ptr<RandomAccessSource>> open_fd_source(
    int fd,
    std::string_view label,
    FileBackendPreference /*backend*/
) {
    if (fd < 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid negative file descriptor");
    }
    const int dup_fd = dup(fd);
    if (dup_fd < 0) {
        return Status::error(StatusCode::IoError, "dup(fd) failed");
    }
    std::FILE* fp = fdopen(dup_fd, "rb");
    if (fp == nullptr) {
        close(dup_fd);
        return Status::error(StatusCode::IoError, "fdopen failed");
    }
    if (fseeko(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "fseeko failed on fd");
    }
    const off_t len = ftello(fp);
    if (len < 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "ftello failed on fd");
    }
    fseeko(fp, 0, SEEK_SET);

    class PosixStdioFdSource final : public RandomAccessSource {
    public:
        PosixStdioFdSource(std::FILE* f, uint64_t s, std::string l)
            : fp_(f), size_(s), label_(std::move(l)) {}
        ~PosixStdioFdSource() override {
            if (fp_ != nullptr) {
                std::fclose(fp_);
            }
        }
        uint64_t size() const noexcept override { return size_; }
        std::string_view source_label() const noexcept override { return label_; }
        std::string_view backend_name() const noexcept override { return "stdio-fd"; }

        Result<std::vector<std::byte>> read_slice(uint64_t offset, size_t length) const override {
            uint64_t end = 0;
            if (!checked_add_u64(offset, length, end) || end > size_) {
                return Status::error(StatusCode::OutOfRange, "stdio-fd read_slice out of bounds");
            }
            std::vector<std::byte> buf(length);
            if (length == 0) {
                return buf;
            }
            std::lock_guard<std::mutex> lock(mu_);
            if (fseeko(fp_, static_cast<off_t>(offset), SEEK_SET) != 0) {
                return Status::error(StatusCode::IoError, "stdio-fd seek failed");
            }
            if (std::fread(buf.data(), 1, length, fp_) != length) {
                return Status::error(StatusCode::IoError, "stdio-fd short read");
            }
            return buf;
        }

        Result<std::span<const std::byte>> map_slice(uint64_t offset, size_t length) override {
            auto res = read_slice(offset, length);
            if (!res) {
                return res.status();
            }
            if (length == 0) {
                return std::span<const std::byte>{};
            }
            slices_.push_back(std::move(res).value());
            const auto& b = slices_.back();
            return std::span<const std::byte>(b.data(), b.size());
        }

    private:
        std::FILE* fp_ = nullptr;
        uint64_t size_ = 0;
        std::string label_;
        mutable std::mutex mu_;
        std::vector<std::vector<std::byte>> slices_;
    };

    const std::string resolved = label.empty() ? ("fd:" + std::to_string(fd)) : std::string(label);
    return std::unique_ptr<RandomAccessSource>(
        new PosixStdioFdSource(fp, static_cast<uint64_t>(len), resolved)
    );
}

Result<std::unique_ptr<HttpRangeClient>> create_default_http_client() {
    return Status::error(
        StatusCode::HttpError,
        "Native HTTP client for this platform is scheduled for Phase 4 (libcurl / NSURLSession / JNI)"
    );
}

std::optional<std::string> get_env_utf8(std::string_view utf8_name) {
    const std::string key(utf8_name);
    const char* val = std::getenv(key.c_str());
    if (val == nullptr || val[0] == '\0') {
        return std::nullopt;
    }
    return std::string(val);
}

} // namespace mv::platform
