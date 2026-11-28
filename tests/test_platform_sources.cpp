// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "platform/file_source.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

std::filesystem::path make_temp_dir(const char* tag) {
    auto dir = std::filesystem::temp_directory_path() /
               (std::string("modelviz_test_") + tag);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

} // namespace

MV_TEST(platform_sources, win32_mmap_stdio_buffer_and_fd_parity) {
    const auto dir = make_temp_dir("platform_io");
    // Include non-ASCII UTF-8 characters in filename to verify UTF-8 path handling on Windows 11
    const auto utf8_rel = std::u8string(u8"модель_测试_128k.bin");
    const auto file_path = dir / std::filesystem::path(utf8_rel);

    // Write 150 KiB (> two 64 KiB Windows allocation granularity pages) of deterministic data
    constexpr size_t kTotalBytes = 150 * 1024 + 37;
    std::vector<uint8_t> payload(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) {
        payload[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }
    {
        std::ofstream ofs(file_path, std::ios::binary);
        MV_ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    const std::string utf8_path = path_to_utf8(file_path);
    MV_ASSERT_EQ(
        mv::platform::probe_utf8_path(utf8_path),
        mv::platform::PathKind::RegularFile
    );

    // 1. Default mmap backend (`win32-mmap` on Windows)
    auto mmap_res = mv::platform::open_file_utf8(
        utf8_path, mv::platform::FileBackendPreference::Mmap
    );
    MV_ASSERT_TRUE(mmap_res.is_ok());
    auto& mmap_src = *mmap_res.value();
    MV_ASSERT_EQ(mmap_src.size(), static_cast<uint64_t>(kTotalBytes));
#if defined(_WIN32)
    MV_ASSERT_EQ(mmap_src.backend_name(), "win32-mmap");
#endif

    // Cross-granularity boundary slice [65500, 65500 + 200)
    auto s1 = mmap_src.map_slice(65500, 200);
    MV_ASSERT_TRUE(s1.is_ok());
    MV_ASSERT_EQ(s1.value().size(), static_cast<size_t>(200));
    for (size_t i = 0; i < 200; ++i) {
        MV_ASSERT_EQ(static_cast<uint8_t>(s1.value()[i]), payload[65500 + i]);
    }

    // Out-of-bounds must return OutOfRange
    auto oob = mmap_src.map_slice(kTotalBytes - 10, 20);
    MV_ASSERT_FALSE(oob.is_ok());
    MV_ASSERT_EQ(oob.status().code(), mv::StatusCode::OutOfRange);

    // 2. Portable stdio backend
    auto stdio_res = mv::platform::open_file_stdio_utf8(utf8_path);
    MV_ASSERT_TRUE(stdio_res.is_ok());
    auto& stdio_src = *stdio_res.value();
    MV_ASSERT_EQ(stdio_src.backend_name(), "stdio");
    auto s2 = stdio_src.read_slice(65500, 200);
    MV_ASSERT_TRUE(s2.is_ok());
    for (size_t i = 0; i < 200; ++i) {
        MV_ASSERT_EQ(static_cast<uint8_t>(s2.value()[i]), payload[65500 + i]);
    }

    // 3. OS file descriptor (`open_fd_source`) without closing caller's fd
    const auto ascii_file = dir / "fd_check.bin";
    {
        std::ofstream ofs(ascii_file, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(payload.data()), 4096);
    }
#if defined(_WIN32)
    int fd = -1;
    MV_ASSERT_EQ(_wsopen_s(&fd, ascii_file.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0), 0);
#else
    int fd = ::open(ascii_file.c_str(), O_RDONLY);
#endif
    MV_ASSERT_TRUE(fd >= 0);
    {
        auto fd_src_res = mv::platform::open_fd_source(fd, "test_fd");
        MV_ASSERT_TRUE(fd_src_res.is_ok());
        MV_ASSERT_EQ(fd_src_res.value()->size(), 4096ULL);
        auto fd_slice = fd_src_res.value()->map_slice(100, 64);
        MV_ASSERT_TRUE(fd_slice.is_ok());
        for (size_t i = 0; i < 64; ++i) {
            MV_ASSERT_EQ(static_cast<uint8_t>(fd_slice.value()[i]), payload[100 + i]);
        }
    }
    // Caller's fd must still be valid after fd_src_res is destroyed
#if defined(_WIN32)
    MV_ASSERT_EQ(_close(fd), 0);
#else
    MV_ASSERT_EQ(::close(fd), 0);
#endif

    // 4. Path traversal & Windows drive-relative/ADS guards
    auto trav = mv::platform::join_utf8_sibling_path(path_to_utf8(dir), "../escape.safetensors");
    MV_ASSERT_FALSE(trav.is_ok());
    auto drive_rel = mv::platform::join_utf8_sibling_path(path_to_utf8(dir), "C:secret.safetensors");
    MV_ASSERT_FALSE(drive_rel.is_ok());
    auto unc = mv::platform::join_utf8_sibling_path(path_to_utf8(dir), "\\\\server\\share\\x.safetensors");
    MV_ASSERT_FALSE(unc.is_ok());
    auto ads = mv::platform::join_utf8_sibling_path(path_to_utf8(dir), "model.safetensors:ads");
    MV_ASSERT_FALSE(ads.is_ok());

    mmap_res.value().reset();
    stdio_res.value().reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
