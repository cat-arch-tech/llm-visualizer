// SPDX-License-Identifier: AGPL-3.0-or-later

#include "platform/file_source.hpp"
#include "common/endian.hpp"

#include <windows.h>
#include <io.h>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace mv::platform {

namespace {

Result<std::wstring> utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) {
        return std::wstring{};
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8,
        MB_ERR_INVALID_CHARS,
        utf8.data(),
        static_cast<int>(utf8.size()),
        nullptr,
        0
    );
    if (needed <= 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid UTF-8 path string");
    }
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    const int written = MultiByteToWideChar(
        CP_UTF8,
        MB_ERR_INVALID_CHARS,
        utf8.data(),
        static_cast<int>(utf8.size()),
        wide.data(),
        needed
    );
    if (written != needed) {
        return Status::error(StatusCode::InvalidArgument, "UTF-8 to UTF-16 conversion failed");
    }
    return wide;
}

uint64_t query_allocation_granularity() noexcept {
    SYSTEM_INFO sys_info{};
    GetSystemInfo(&sys_info);
    return sys_info.dwAllocationGranularity > 0
               ? static_cast<uint64_t>(sys_info.dwAllocationGranularity)
               : 65536ULL;
}

struct MappedView {
    uint64_t aligned_offset = 0;
    size_t mapped_length = 0;
    const std::byte* base_ptr = nullptr;

    ~MappedView() {
        if (base_ptr != nullptr) {
            UnmapViewOfFile(base_ptr);
            base_ptr = nullptr;
        }
    }

    MappedView() = default;
    MappedView(const MappedView&) = delete;
    MappedView& operator=(const MappedView&) = delete;

    MappedView(MappedView&& other) noexcept
        : aligned_offset(other.aligned_offset),
          mapped_length(other.mapped_length),
          base_ptr(other.base_ptr) {
        other.base_ptr = nullptr;
        other.mapped_length = 0;
    }

    MappedView& operator=(MappedView&& other) noexcept {
        if (this != &other) {
            if (base_ptr != nullptr) {
                UnmapViewOfFile(base_ptr);
            }
            aligned_offset = other.aligned_offset;
            mapped_length = other.mapped_length;
            base_ptr = other.base_ptr;
            other.base_ptr = nullptr;
            other.mapped_length = 0;
        }
        return *this;
    }
};

// Zero-copy Win32 memory-mapped source using CreateFileW + CreateFileMappingW + MapViewOfFile.
// Maps ONLY the requested header windows aligned to OS allocation granularity (64 KiB) so
// multi-gigabyte tensor weight payloads are NEVER mapped or paged in during inspection.
class Win32MappedFileSource final : public RandomAccessSource {
public:
    Win32MappedFileSource(
        HANDLE file_handle,
        HANDLE mapping_handle,
        uint64_t file_size,
        std::string label
    )
        : file_handle_(file_handle),
          mapping_handle_(mapping_handle),
          size_(file_size),
          granularity_(query_allocation_granularity()),
          label_(std::move(label)) {}

    ~Win32MappedFileSource() override {
        views_.clear();
        if (mapping_handle_ != nullptr) {
            CloseHandle(mapping_handle_);
            mapping_handle_ = nullptr;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
    }

    Win32MappedFileSource(const Win32MappedFileSource&) = delete;
    Win32MappedFileSource& operator=(const Win32MappedFileSource&) = delete;

    uint64_t size() const noexcept override { return size_; }
    std::string_view source_label() const noexcept override { return label_; }
    std::string_view backend_name() const noexcept override { return "win32-mmap"; }

    Result<std::vector<std::byte>> read_slice(uint64_t offset, size_t length) const override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > size_) {
            return Status::error(
                StatusCode::OutOfRange,
                "Win32 read_slice exceeds file size (" + std::to_string(size_) + " bytes)"
            );
        }
        std::vector<std::byte> out(length);
        if (length == 0) {
            return out;
        }

        // Map a temporary read-only view for const read_slice without mutating cached views_
        const uint64_t aligned_off = (offset / granularity_) * granularity_;
        const uint64_t delta = offset - aligned_off;
        uint64_t view_len_u64 = 0;
        if (!checked_add_u64(delta, length, view_len_u64)) {
            return Status::error(StatusCode::OutOfRange, "Overflow computing MapViewOfFile window");
        }

        const DWORD off_high = static_cast<DWORD>(aligned_off >> 32);
        const DWORD off_low = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        const void* ptr = MapViewOfFile(
            mapping_handle_,
            FILE_MAP_READ,
            off_high,
            off_low,
            static_cast<SIZE_T>(view_len_u64)
        );
        if (ptr == nullptr) {
            return Status::error(
                StatusCode::IoError,
                "MapViewOfFile failed in read_slice (Win32 error " +
                    std::to_string(GetLastError()) + ")"
            );
        }
        const auto* bytes_ptr = static_cast<const std::byte*>(ptr) + static_cast<size_t>(delta);
        std::memcpy(out.data(), bytes_ptr, length);
        UnmapViewOfFile(ptr);
        return out;
    }

    Result<std::span<const std::byte>> map_slice(uint64_t offset, size_t length) override {
        uint64_t end = 0;
        if (!checked_add_u64(offset, length, end) || end > size_) {
            return Status::error(
                StatusCode::OutOfRange,
                "Win32 map_slice exceeds file size (" + std::to_string(size_) + " bytes)"
            );
        }
        if (length == 0) {
            return std::span<const std::byte>{};
        }

        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& view : views_) {
            if (offset >= view.aligned_offset &&
                end <= view.aligned_offset + view.mapped_length) {
                const size_t delta = static_cast<size_t>(offset - view.aligned_offset);
                return std::span<const std::byte>(view.base_ptr + delta, length);
            }
        }

        const uint64_t aligned_off = (offset / granularity_) * granularity_;
        const uint64_t delta = offset - aligned_off;
        uint64_t raw_needed = 0;
        if (!checked_add_u64(delta, length, raw_needed)) {
            return Status::error(StatusCode::OutOfRange, "Overflow computing MapViewOfFile size");
        }
        // Align mapping length up to 64 KiB (clamped to remaining file size) so small sequential
        // header reads (e.g., 8-byte length followed by JSON header) reuse the same view.
        uint64_t view_len_u64 = align_up_u64(raw_needed, granularity_);
        const uint64_t max_avail = size_ - aligned_off;
        if (view_len_u64 > max_avail) {
            view_len_u64 = max_avail;
        }

        const DWORD off_high = static_cast<DWORD>(aligned_off >> 32);
        const DWORD off_low = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        const void* ptr = MapViewOfFile(
            mapping_handle_,
            FILE_MAP_READ,
            off_high,
            off_low,
            static_cast<SIZE_T>(view_len_u64)
        );
        if (ptr == nullptr) {
            return Status::error(
                StatusCode::IoError,
                "MapViewOfFile failed (Win32 error " + std::to_string(GetLastError()) + ")"
            );
        }

        MappedView mv_view;
        mv_view.aligned_offset = aligned_off;
        mv_view.mapped_length = static_cast<size_t>(view_len_u64);
        mv_view.base_ptr = static_cast<const std::byte*>(ptr);
        views_.push_back(std::move(mv_view));

        const auto& stored = views_.back();
        return std::span<const std::byte>(
            stored.base_ptr + static_cast<size_t>(delta),
            length
        );
    }

private:
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_handle_ = nullptr;
    uint64_t size_ = 0;
    uint64_t granularity_ = 65536;
    std::string label_;
    std::mutex mutex_;
    std::vector<MappedView> views_;
};

Result<std::unique_ptr<RandomAccessSource>> create_win32_mmap_from_owned_handle(
    HANDLE file_handle,
    std::string label
) {
    LARGE_INTEGER file_size_li{};
    if (!GetFileSizeEx(file_handle, &file_size_li) || file_size_li.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(file_handle);
        return Status::error(
            StatusCode::IoError,
            "GetFileSizeEx failed for '" + label + "' (Win32 error " + std::to_string(err) + ")"
        );
    }

    const auto file_size = static_cast<uint64_t>(file_size_li.QuadPart);
    if (file_size == 0) {
        // CreateFileMappingW rejects 0-byte files; return valid 0-length Win32MappedFileSource.
        return std::unique_ptr<RandomAccessSource>(
            new Win32MappedFileSource(file_handle, nullptr, 0, std::move(label))
        );
    }

    HANDLE mapping = CreateFileMappingW(
        file_handle,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr
    );
    if (mapping == nullptr) {
        const DWORD err = GetLastError();
        CloseHandle(file_handle);
        return Status::error(
            StatusCode::IoError,
            "CreateFileMappingW failed for '" + label + "' (Win32 error " +
                std::to_string(err) + ")"
        );
    }

    return std::unique_ptr<RandomAccessSource>(
        new Win32MappedFileSource(file_handle, mapping, file_size, std::move(label))
    );
}

} // namespace

Result<std::unique_ptr<RandomAccessSource>> open_file_utf8(
    std::string_view utf8_path,
    FileBackendPreference backend
) {
    if (utf8_path.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty file path");
    }
    if (backend == FileBackendPreference::Stdio) {
        return open_file_stdio_utf8(utf8_path);
    }

    auto wide_res = utf8_to_wide(utf8_path);
    if (!wide_res) {
        return wide_res.status();
    }

    HANDLE hfile = CreateFileW(
        wide_res.value().c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr
    );
    if (hfile == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return Status::error(
                StatusCode::NotFound,
                "File not found: " + std::string(utf8_path)
            );
        }
        if (backend == FileBackendPreference::Auto) {
            return open_file_stdio_utf8(utf8_path);
        }
        return Status::error(
            StatusCode::IoError,
            "CreateFileW failed for '" + std::string(utf8_path) + "' (Win32 error " +
                std::to_string(err) + ")"
        );
    }

    auto mmap_res = create_win32_mmap_from_owned_handle(hfile, std::string(utf8_path));
    if (!mmap_res && backend == FileBackendPreference::Auto) {
        return open_file_stdio_utf8(utf8_path);
    }
    return mmap_res;
}

Result<std::unique_ptr<RandomAccessSource>> open_fd_source(
    int fd,
    std::string_view label,
    FileBackendPreference backend
) {
    if (fd < 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid negative file descriptor");
    }
    const std::string resolved_label = label.empty() ? ("fd:" + std::to_string(fd))
                                                     : std::string(label);

    if (backend != FileBackendPreference::Stdio) {
        const intptr_t osf = _get_osfhandle(fd);
        if (osf != -1 && reinterpret_cast<HANDLE>(osf) != INVALID_HANDLE_VALUE) {
            HANDLE dup_handle = INVALID_HANDLE_VALUE;
            if (DuplicateHandle(
                    GetCurrentProcess(),
                    reinterpret_cast<HANDLE>(osf),
                    GetCurrentProcess(),
                    &dup_handle,
                    GENERIC_READ,
                    FALSE,
                    0
                )) {
                auto mmap_res = create_win32_mmap_from_owned_handle(dup_handle, resolved_label);
                if (mmap_res || backend == FileBackendPreference::Mmap) {
                    return mmap_res;
                }
            }
        } else if (backend == FileBackendPreference::Mmap) {
            return Status::error(StatusCode::InvalidArgument, "Invalid CRT file descriptor");
        }
    }

    // Fallback to duplicated CRT fd + FILE* stdio stream
    const int dup_fd = _dup(fd);
    if (dup_fd < 0) {
        return Status::error(StatusCode::IoError, "Failed to _dup file descriptor");
    }
    std::FILE* fp = _fdopen(dup_fd, "rb");
    if (fp == nullptr) {
        _close(dup_fd);
        return Status::error(StatusCode::IoError, "Failed to _fdopen duplicated descriptor");
    }
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "Descriptor is not seekable");
    }
    const long long len = _ftelli64(fp);
    if (len < 0) {
        std::fclose(fp);
        return Status::error(StatusCode::IoError, "Failed to determine descriptor length");
    }
    _fseeki64(fp, 0, SEEK_SET);

    // Read header/content via temporary owned buffer or stdio wrapper: reuse open_file_stdio logic
    // by exposing a clean fd-backed source.
    class StdioFdSource final : public RandomAccessSource {
    public:
        StdioFdSource(std::FILE* f, uint64_t sz, std::string lbl)
            : fp_(f), size_(sz), label_(std::move(lbl)) {}
        ~StdioFdSource() override {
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
            if (_fseeki64(fp_, static_cast<long long>(offset), SEEK_SET) != 0) {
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
            const auto& back = slices_.back();
            return std::span<const std::byte>(back.data(), back.size());
        }

    private:
        std::FILE* fp_ = nullptr;
        uint64_t size_ = 0;
        std::string label_;
        mutable std::mutex mu_;
        std::vector<std::vector<std::byte>> slices_;
    };

    return std::unique_ptr<RandomAccessSource>(
        new StdioFdSource(fp, static_cast<uint64_t>(len), resolved_label)
    );
}

} // namespace mv::platform
