// SPDX-License-Identifier: AGPL-3.0-or-later

#include "common/dtype.hpp"
#include "common/endian.hpp"

#include <array>
#include <cctype>
#include <string>

namespace mv {

namespace {

// Matches upstream ggml_type enum IDs (0..39) with exact block_size and byte type_size.
constexpr std::array<DtypeInfo, 40> kGgufTypes = {{
    {"F32",        1,   4,   false}, // 0
    {"F16",        1,   2,   false}, // 1
    {"Q4_0",       32,  18,  true},  // 2
    {"Q4_1",       32,  20,  true},  // 3
    {"Q4_2",       16,  10,  true},  // 4 (deprecated)
    {"Q4_3",       16,  12,  true},  // 5 (deprecated)
    {"Q5_0",       32,  22,  true},  // 6
    {"Q5_1",       32,  24,  true},  // 7
    {"Q8_0",       32,  34,  true},  // 8
    {"Q8_1",       32,  36,  true},  // 9
    {"Q2_K",       256, 84,  true},  // 10
    {"Q3_K",       256, 110, true},  // 11
    {"Q4_K",       256, 144, true},  // 12
    {"Q5_K",       256, 176, true},  // 13
    {"Q6_K",       256, 210, true},  // 14
    {"Q8_K",       256, 292, true},  // 15
    {"IQ2_XXS",    256, 66,  true},  // 16
    {"IQ2_XS",     256, 74,  true},  // 17
    {"IQ3_XXS",    256, 98,  true},  // 18
    {"IQ1_S",      256, 50,  true},  // 19
    {"IQ4_NL",     32,  18,  true},  // 20
    {"IQ3_S",      256, 110, true},  // 21
    {"IQ2_S",      256, 82,  true},  // 22
    {"IQ4_XS",     256, 136, true},  // 23
    {"I8",         1,   1,   false}, // 24
    {"I16",        1,   2,   false}, // 25
    {"I32",        1,   4,   false}, // 26
    {"I64",        1,   8,   false}, // 27
    {"F64",        1,   8,   false}, // 28
    {"IQ1_M",      256, 56,  true},  // 29
    {"BF16",       1,   2,   false}, // 30
    {"Q4_0_4_4",   32,  18,  true},  // 31
    {"Q4_0_4_8",   32,  18,  true},  // 32
    {"Q4_0_8_8",   32,  18,  true},  // 33
    {"TQ1_0",      256, 54,  true},  // 34
    {"TQ2_0",      256, 66,  true},  // 35
    {"IQ4_NL_4_4", 32,  18,  true},  // 36
    {"IQ4_NL_4_8", 32,  18,  true},  // 37
    {"IQ4_NL_8_8", 32,  18,  true},  // 38
    {"MXFP4",      32,  17,  true},  // 39
}};

struct SafeTensorsDtypeEntry {
    std::string_view key;
    DtypeInfo info;
};

constexpr std::array<SafeTensorsDtypeEntry, 18> kSafeTensorsTypes = {{
    {"F64",     {"F64",     1, 8, false}},
    {"F32",     {"F32",     1, 4, false}},
    {"F16",     {"F16",     1, 2, false}},
    {"BF16",    {"BF16",    1, 2, false}},
    {"I64",     {"I64",     1, 8, false}},
    {"U64",     {"U64",     1, 8, false}},
    {"I32",     {"I32",     1, 4, false}},
    {"U32",     {"U32",     1, 4, false}},
    {"I16",     {"I16",     1, 2, false}},
    {"U16",     {"U16",     1, 2, false}},
    {"I8",      {"I8",      1, 1, false}},
    {"U8",      {"U8",      1, 1, false}},
    {"BOOL",    {"BOOL",    1, 1, false}},
    {"F8_E4M3", {"F8_E4M3", 1, 1, true}},
    {"F8_E5M2", {"F8_E5M2", 1, 1, true}},
    {"F8_E8M0", {"F8_E8M0", 1, 1, true}},
    {"F6_E2M3", {"F6_E2M3", 4, 3, true}},
    {"F4",      {"F4",      2, 1, true}},
}};

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::toupper(ca) != std::toupper(cb)) {
            return false;
        }
    }
    return true;
}

} // namespace

std::optional<DtypeInfo> gguf_dtype_info(uint32_t ggml_type) noexcept {
    if (ggml_type < kGgufTypes.size()) {
        return kGgufTypes[ggml_type];
    }
    return std::nullopt;
}

std::optional<DtypeInfo> safetensors_dtype_info(std::string_view dtype_str) noexcept {
    for (const auto& entry : kSafeTensorsTypes) {
        if (iequals_ascii(dtype_str, entry.key)) {
            return entry.info;
        }
    }
    if (iequals_ascii(dtype_str, "F6_E3M2")) {
        return DtypeInfo{"F6_E3M2", 4, 3, true};
    }
    if (iequals_ascii(dtype_str, "F4_E2M1")) {
        return DtypeInfo{"F4_E2M1", 2, 1, true};
    }
    return std::nullopt;
}

bool compute_gguf_tensor_bytes(
    const DtypeInfo& info,
    const uint64_t* dims,
    uint32_t n_dims,
    uint64_t& out_elements,
    uint64_t& out_bytes
) noexcept {
    if (info.block_size == 0) {
        return false;
    }
    if (n_dims == 0) {
        if (info.block_size != 1) {
            return false;
        }
        out_elements = 1;
        out_bytes = info.type_size;
        return true;
    }

    uint64_t total_elems = 1;
    for (uint32_t i = 0; i < n_dims; ++i) {
        if (!checked_mul_u64(total_elems, dims[i], total_elems)) {
            return false;
        }
    }
    out_elements = total_elems;
    if (total_elems == 0) {
        out_bytes = 0;
        return true;
    }

    // In GGML, ne[0] (dims[0]) is packed into whole quantization blocks of block_size.
    if (dims[0] % info.block_size == 0) {
        const uint64_t blocks_per_row = dims[0] / info.block_size;
        uint64_t row_bytes = 0;
        if (!checked_mul_u64(blocks_per_row, info.type_size, row_bytes)) {
            return false;
        }
        uint64_t num_rows = 1;
        for (uint32_t i = 1; i < n_dims; ++i) {
            if (!checked_mul_u64(num_rows, dims[i], num_rows)) {
                return false;
            }
        }
        return checked_mul_u64(row_bytes, num_rows, out_bytes);
    }

    // Fallback if a synthetic tensor has total_elems divisible or ceil-blocked.
    uint64_t padded = 0;
    if (!checked_add_u64(total_elems, info.block_size - 1, padded)) {
        return false;
    }
    const uint64_t blocks = padded / info.block_size;
    return checked_mul_u64(blocks, info.type_size, out_bytes);
}

} // namespace mv
