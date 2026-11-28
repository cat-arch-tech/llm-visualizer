// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mv::platform {

enum class FileBackendPreference {
    Auto = MV_FILE_BACKEND_AUTO,
    Mmap = MV_FILE_BACKEND_MMAP,
    Stdio = MV_FILE_BACKEND_STDIO,
};

enum class PathKind {
    NotFound,
    RegularFile,
    Directory,
    Other,
};

// Narrow OS-agnostic random-access data source for zero-copy header inspection.
// Implementations NEVER map or read weight payloads unless explicitly requested by offset/length.
class RandomAccessSource {
public:
    virtual ~RandomAccessSource() = default;

    [[nodiscard]] virtual uint64_t size() const noexcept = 0;
    [[nodiscard]] virtual std::string_view source_label() const noexcept = 0;
    [[nodiscard]] virtual std::string_view backend_name() const noexcept = 0;

    // Copies [offset, offset + length) into a newly allocated vector.
    [[nodiscard]] virtual Result<std::vector<std::byte>> read_slice(
        uint64_t offset,
        size_t length
    ) const = 0;

    // Zero-copy view over [offset, offset + length) for mmap/buffer backends, or
    // pinned slice buffer for stdio backends. Returned span remains valid for the
    // lifetime of this RandomAccessSource instance.
    [[nodiscard]] virtual Result<std::span<const std::byte>> map_slice(
        uint64_t offset,
        size_t length
    ) = 0;
};

// Inspect whether a UTF-8 filesystem path exists and whether it is a file or directory.
[[nodiscard]] PathKind probe_utf8_path(std::string_view utf8_path) noexcept;

// Join a UTF-8 directory path and a relative UTF-8 child filename (rejects '..' traversal).
[[nodiscard]] Result<std::string> join_utf8_sibling_path(
    std::string_view base_dir_utf8,
    std::string_view relative_name_utf8
);

// Extract parent directory of a UTF-8 file path (returns "." if bare filename).
[[nodiscard]] std::string parent_utf8_dir(std::string_view utf8_file_path);

// List regular file basenames (UTF-8) directly inside a directory (non-recursive).
[[nodiscard]] Result<std::vector<std::string>> list_utf8_dir_regular_files(
    std::string_view utf8_dir_path
);

// Open a local file by UTF-8 path using the preferred backend (Win32 MapViewOfFile on Windows,
// with automatic or explicit fallback to portable stdio).
[[nodiscard]] Result<std::unique_ptr<RandomAccessSource>> open_file_utf8(
    std::string_view utf8_path,
    FileBackendPreference backend = FileBackendPreference::Auto
);

// Portable FILE* implementation exposed directly for testing and non-mmap environments.
[[nodiscard]] Result<std::unique_ptr<RandomAccessSource>> open_file_stdio_utf8(
    std::string_view utf8_path
);

// Open an OS file descriptor (e.g., POSIX/CRT fd or Android SAF ContentResolver fd) without
// taking ownership of or closing the caller's descriptor.
[[nodiscard]] Result<std::unique_ptr<RandomAccessSource>> open_fd_source(
    int fd,
    std::string_view label,
    FileBackendPreference backend = FileBackendPreference::Auto
);

// Wrap a raw non-owning caller buffer (zero-copy) or copy into an owned memory source.
[[nodiscard]] std::unique_ptr<RandomAccessSource> make_borrowed_buffer_source(
    std::span<const std::byte> bytes,
    std::string label
);

[[nodiscard]] std::unique_ptr<RandomAccessSource> make_owned_buffer_source(
    std::vector<std::byte> bytes,
    std::string label
);

} // namespace mv::platform
