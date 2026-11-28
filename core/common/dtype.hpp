// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace mv {

struct DtypeInfo {
    std::string_view canonical_name;
    uint32_t block_size = 1;     // Number of elements per quantization block (1 for unquantized)
    uint32_t type_size = 0;      // Byte size per quantization block
    bool is_quantized = false;

    [[nodiscard]] constexpr double bits_per_weight() const noexcept {
        return block_size == 0 ? 0.0 : (8.0 * static_cast<double>(type_size)) / static_cast<double>(block_size);
    }
};

// Lookup GGUF ggml_type enum (v2/v3: standard floats/ints, K-quants, I-quants, TQ, BF16, MXFP4).
[[nodiscard]] std::optional<DtypeInfo> gguf_dtype_info(uint32_t ggml_type) noexcept;

// Lookup SafeTensors dtype string ("BF16", "F16", "F32", "F8_E4M3", "I8", "U8", "F4", etc.).
[[nodiscard]] std::optional<DtypeInfo> safetensors_dtype_info(std::string_view dtype_str) noexcept;

// Compute exact tensor payload byte size from dimensions and DtypeInfo with overflow checking.
// For GGUF, dims[0] is the contiguous row dimension aligned to block_size.
[[nodiscard]] bool compute_gguf_tensor_bytes(
    const DtypeInfo& info,
    const uint64_t* dims,
    uint32_t n_dims,
    uint64_t& out_elements,
    uint64_t& out_bytes
) noexcept;

} // namespace mv
