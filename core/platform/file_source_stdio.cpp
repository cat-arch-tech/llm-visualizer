// SPDX-License-Identifier: AGPL-3.0-or-later

#include "platform/file_source.hpp"
#include "common/endian.hpp"

#include <cstdio>
#include <filesystem>
#include <mutex>

namespace mv::platform {

namespace {

std::filesystem::path utf8_to_fs_path(std::string_view utf8_str) {
    const std::u8string_view u8v(
        reinterpret_cast<const char8_t*>(utf8_str.data()),
        utf8_str.size()
    );
    return std::filesystem::path(u8v);
}

std::string fs_path_to_utf8(const std::filesystem::path& p) {
    const std::u8string u8s = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8s.data()), u8s.size());
}

int seek64(std::FILE* fp, uint64_t offset, int origin) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<long long>(offset), origin);
#else
    return fseeko(fp, static_cast<off_t>(offset), origin);
#endif
}

int64_t tell64(std::FILE* fp) noexcept {
#if defined(_WIN32)
    return _ftelli64(fp);
#else
    return static_cast<int64_t>(ftello(fp));
#endif
}

std::FILE* fopen_utf8_readonly(const std::filesystem::path& fs_path) noexcept {
#if defined(_WIN32)
    std::FILE* fp = nullptr;
    if (_wfopen_s(&fp, fs_path.c_str(), L"rb") != 0) {
        return nullptr;
    }
    return fp;
#else
    return std::fopen(fs_path.c_str(), "rb");
#endif
}

struct PinnedSlice {
    uint64_t offset = 0;
    std::vector<std::byte> data;
};

class StdioFileSource final : public RandomAccessSource {
public:
    StdioFileSource(std::FILE* fp, uint64_t size, std::string label)
        : fp_(fp), size_(size), label_(std::move(label)) {}

    ~StdioFileSource() override {
        if (fp_ != nullptr) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    StdioFileSource(const StdioFileSource&) = delete;
    StdioFileSource& operator=(const StdioFileSource&) = delete;

    uint64_t size() const noexcept override { return size_; }
    std::string_view source_label() const noexcept override { return label_; }
    std::string_view backend_name() const noexcept override { return "stdio"; }

    Result<std::vector<std::byte>> read_slice(uint64_t offset, size_t length) const override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > size_) {
            return Status::error(
                StatusCode::OutOfRange,
                "stdio read_slice exceeds file size (" + std::to_string(size_) + " bytes)"
            );
        }
        std::vector<std::byte> buf(length);
        if (length == 0) {
            return buf;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (seek64(fp_, offset, SEEK_SET) != 0) {
            return Status::error(StatusCode::IoError, "stdio seek failed on '" + label_ + "'");
        }
        const size_t nread = std::fread(buf.data(), 1, length, fp_);
        if (nread != length) {
            return Status::error(
                StatusCode::IoError,
                "stdio short read on '" + label_ + "' (expected " + std::to_string(length) +
                    ", got " + std::to_string(nread) + ")"
            );
        }
        return buf;
    }

    Result<std::span<const std::byte>> map_slice(uint64_t offset, size_t length) override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > size_) {
            return Status::error(
                StatusCode::OutOfRange,
                "stdio map_slice exceeds file size (" + std::to_string(size_) + " bytes)"
            );
        }
        if (length == 0) {
            return std::span<const std::byte>{};
        }

        // Reuse any already-pinned slice covering [offset, offset + length)
        for (const auto& pinned : pinned_slices_) {
            if (offset >= pinned.offset &&
                end <= pinned.offset + pinned.data.size()) {
                const size_t delta = static_cast<size_t>(offset - pinned.offset);
                return std::span<const std::byte>(pinned.data.data() + delta, length);
            }
        }

        auto slice_res = read_slice(offset, length);
        if (!slice_res) {
            return slice_res.status();
        }
        pinned_slices_.push_back(PinnedSlice{offset, std::move(slice_res).value()});
        const auto& stored = pinned_slices_.back();
        return std::span<const std::byte>(stored.data.data(), stored.data.size());
    }

private:
    std::FILE* fp_ = nullptr;
    uint64_t size_ = 0;
    std::string label_;
    mutable std::mutex mutex_;
    std::vector<PinnedSlice> pinned_slices_;
};

} // namespace

PathKind probe_utf8_path(std::string_view utf8_path) noexcept {
    if (utf8_path.empty()) {
        return PathKind::NotFound;
    }
    std::error_code ec;
    const auto p = utf8_to_fs_path(utf8_path);
    const auto st = std::filesystem::status(p, ec);
    if (ec || !std::filesystem::exists(st)) {
        return PathKind::NotFound;
    }
    if (std::filesystem::is_regular_file(st)) {
        return PathKind::RegularFile;
    }
    if (std::filesystem::is_directory(st)) {
        return PathKind::Directory;
    }
    return PathKind::Other;
}

Result<std::string> join_utf8_sibling_path(
    std::string_view base_dir_utf8,
    std::string_view relative_name_utf8
) {
    if (relative_name_utf8.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Relative sibling filename is empty");
    }
    if (relative_name_utf8.find(':') != std::string_view::npos ||
        relative_name_utf8.find('\\') != std::string_view::npos) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Unsafe characters (':' or '\\') rejected in sibling filename: " +
                std::string(relative_name_utf8)
        );
    }
    const auto rel = utf8_to_fs_path(relative_name_utf8);
    if (rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Shard/sibling path must be strictly relative: " + std::string(relative_name_utf8)
        );
    }
    for (const auto& part : rel) {
        if (part == "..") {
            return Status::error(
                StatusCode::InvalidArgument,
                "Path traversal ('..') rejected in sibling filename: " +
                    std::string(relative_name_utf8)
            );
        }
    }
    const auto base = base_dir_utf8.empty() ? std::filesystem::path(".")
                                            : utf8_to_fs_path(base_dir_utf8);
    return fs_path_to_utf8(base / rel);
}

std::string parent_utf8_dir(std::string_view utf8_file_path) {
    const auto p = utf8_to_fs_path(utf8_file_path);
    const auto parent = p.parent_path();
    return parent.empty() ? std::string(".") : fs_path_to_utf8(parent);
}

Result<std::vector<std::string>> list_utf8_dir_regular_files(std::string_view utf8_dir_path) {
    std::error_code ec;
    const auto dir_p = utf8_to_fs_path(utf8_dir_path);
    std::vector<std::string> names;
    for (std::filesystem::directory_iterator it(dir_p, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code st_ec;
        if (it->is_regular_file(st_ec) && !st_ec) {
            names.push_back(fs_path_to_utf8(it->path().filename()));
        }
    }
    if (ec) {
        return Status::error(
            StatusCode::IoError,
            "Failed listing directory '" + std::string(utf8_dir_path) + "'"
        );
    }
    return names;
}

Result<std::unique_ptr<RandomAccessSource>> open_file_stdio_utf8(std::string_view utf8_path) {
    if (utf8_path.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty file path");
    }
    const auto fs_path = utf8_to_fs_path(utf8_path);
    std::FILE* fp = fopen_utf8_readonly(fs_path);
    if (fp == nullptr) {
        return Status::error(
            StatusCode::NotFound,
            "Failed to open file with stdio: " + std::string(utf8_path)
        );
    }
    if (seek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "Failed to seek end of file: " + std::string(utf8_path));
    }
    const int64_t file_len = tell64(fp);
    if (file_len < 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "Failed to determine file size: " + std::string(utf8_path));
    }
    if (seek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "Failed to rewind file: " + std::string(utf8_path));
    }
    return std::unique_ptr<RandomAccessSource>(
        new StdioFileSource(fp, static_cast<uint64_t>(file_len), std::string(utf8_path))
    );
}

} // namespace mv::platform
