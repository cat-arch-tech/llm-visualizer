// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace mv {

[[nodiscard]] inline constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] inline constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1) {
        return value;
    }
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

[[nodiscard]] inline uint8_t read_u8_le(const std::byte* p) noexcept {
    return static_cast<uint8_t>(p[0]);
}

[[nodiscard]] inline uint16_t read_u16_le(const std::byte* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

[[nodiscard]] inline uint32_t read_u32_le(const std::byte* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

[[nodiscard]] inline uint64_t read_u64_le(const std::byte* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

[[nodiscard]] inline float read_f32_le(const std::byte* p) noexcept {
    const uint32_t bits = read_u32_le(p);
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline double read_f64_le(const std::byte* p) noexcept {
    const uint64_t bits = read_u64_le(p);
    return std::bit_cast<double>(bits);
}

} // namespace mv
