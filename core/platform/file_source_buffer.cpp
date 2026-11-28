// SPDX-License-Identifier: AGPL-3.0-or-later

#include "platform/file_source.hpp"
#include "platform/http_client.hpp"
#include "common/endian.hpp"

#include <cctype>
#include <utility>

namespace mv::platform {

namespace {

class BorrowedBufferSource final : public RandomAccessSource {
public:
    BorrowedBufferSource(std::span<const std::byte> bytes, std::string label)
        : bytes_(bytes), label_(std::move(label)) {}

    uint64_t size() const noexcept override { return bytes_.size(); }
    std::string_view source_label() const noexcept override { return label_; }
    std::string_view backend_name() const noexcept override { return "memory-borrowed"; }

    Result<std::vector<std::byte>> read_slice(uint64_t offset, size_t length) const override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > bytes_.size()) {
            return Status::error(
                StatusCode::OutOfRange,
                "Buffer read_slice out of bounds"
            );
        }
        const auto sub = bytes_.subspan(static_cast<size_t>(offset), length);
        return std::vector<std::byte>(sub.begin(), sub.end());
    }

    Result<std::span<const std::byte>> map_slice(uint64_t offset, size_t length) override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > bytes_.size()) {
            return Status::error(
                StatusCode::OutOfRange,
                "Buffer map_slice out of bounds"
            );
        }
        return bytes_.subspan(static_cast<size_t>(offset), length);
    }

private:
    std::span<const std::byte> bytes_;
    std::string label_;
};

class OwnedBufferSource final : public RandomAccessSource {
public:
    OwnedBufferSource(std::vector<std::byte> bytes, std::string label)
        : bytes_(std::move(bytes)), label_(std::move(label)) {}

    uint64_t size() const noexcept override { return bytes_.size(); }
    std::string_view source_label() const noexcept override { return label_; }
    std::string_view backend_name() const noexcept override { return "memory-owned"; }

    Result<std::vector<std::byte>> read_slice(uint64_t offset, size_t length) const override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > bytes_.size()) {
            return Status::error(
                StatusCode::OutOfRange,
                "Buffer read_slice out of bounds"
            );
        }
        const auto start_it = bytes_.begin() + static_cast<std::ptrdiff_t>(offset);
        return std::vector<std::byte>(start_it, start_it + static_cast<std::ptrdiff_t>(length));
    }

    Result<std::span<const std::byte>> map_slice(uint64_t offset, size_t length) override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > bytes_.size()) {
            return Status::error(
                StatusCode::OutOfRange,
                "Buffer map_slice out of bounds"
            );
        }
        return std::span<const std::byte>(bytes_.data() + static_cast<size_t>(offset), length);
    }

private:
    std::vector<std::byte> bytes_;
    std::string label_;
};

bool iequals_header(std::string_view a, std::string_view b) noexcept {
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

} // namespace

std::unique_ptr<RandomAccessSource> make_borrowed_buffer_source(
    std::span<const std::byte> bytes,
    std::string label
) {
    return std::make_unique<BorrowedBufferSource>(bytes, std::move(label));
}

std::unique_ptr<RandomAccessSource> make_owned_buffer_source(
    std::vector<std::byte> bytes,
    std::string label
) {
    return std::make_unique<OwnedBufferSource>(std::move(bytes), std::move(label));
}

std::optional<std::string_view> HttpResponse::header(std::string_view key) const noexcept {
    for (const auto& h : headers) {
        if (iequals_header(h.name, key)) {
            return h.value;
        }
    }
    return std::nullopt;
}

} // namespace mv::platform
