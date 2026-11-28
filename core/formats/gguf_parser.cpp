// SPDX-License-Identifier: AGPL-3.0-or-later

#include "formats/gguf_parser.hpp"
#include "common/dtype.hpp"
#include "common/endian.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

namespace mv::formats {

namespace {

constexpr uint64_t kMaxGgufHeaderBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB sanity cap
constexpr uint64_t kMaxStringBytes = 64ULL * 1024ULL * 1024ULL;      // 64 MiB single string cap
constexpr uint64_t kMaxMetadataCount = 10ULL * 1000ULL * 1000ULL;
constexpr uint64_t kMaxTensorCount = 10ULL * 1000ULL * 1000ULL;
constexpr uint32_t kMaxTensorDims = 8;

enum GgufValueType : uint32_t {
    GGUF_VAL_UINT8 = 0,
    GGUF_VAL_INT8 = 1,
    GGUF_VAL_UINT16 = 2,
    GGUF_VAL_INT16 = 3,
    GGUF_VAL_UINT32 = 4,
    GGUF_VAL_INT32 = 5,
    GGUF_VAL_FLOAT32 = 6,
    GGUF_VAL_BOOL = 7,
    GGUF_VAL_STRING = 8,
    GGUF_VAL_ARRAY = 9,
    GGUF_VAL_UINT64 = 10,
    GGUF_VAL_INT64 = 11,
    GGUF_VAL_FLOAT64 = 12,
};

const char* gguf_val_type_name(uint32_t vt) noexcept {
    switch (vt) {
        case GGUF_VAL_UINT8: return "uint8";
        case GGUF_VAL_INT8: return "int8";
        case GGUF_VAL_UINT16: return "uint16";
        case GGUF_VAL_INT16: return "int16";
        case GGUF_VAL_UINT32: return "uint32";
        case GGUF_VAL_INT32: return "int32";
        case GGUF_VAL_FLOAT32: return "float32";
        case GGUF_VAL_BOOL: return "bool";
        case GGUF_VAL_STRING: return "string";
        case GGUF_VAL_ARRAY: return "array";
        case GGUF_VAL_UINT64: return "uint64";
        case GGUF_VAL_INT64: return "int64";
        case GGUF_VAL_FLOAT64: return "float64";
        default: return "unknown";
    }
}

uint64_t fixed_scalar_size(uint32_t vt) noexcept {
    switch (vt) {
        case GGUF_VAL_UINT8:
        case GGUF_VAL_INT8:
        case GGUF_VAL_BOOL:
            return 1;
        case GGUF_VAL_UINT16:
        case GGUF_VAL_INT16:
            return 2;
        case GGUF_VAL_UINT32:
        case GGUF_VAL_INT32:
        case GGUF_VAL_FLOAT32:
            return 4;
        case GGUF_VAL_UINT64:
        case GGUF_VAL_INT64:
        case GGUF_VAL_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

bool is_arch_critical_key(std::string_view key) noexcept {
    if (key.starts_with("tokenizer.")) {
        return false;
    }
    return key.find("head_count") != std::string_view::npos ||
           key.find("expert") != std::string_view::npos ||
           key.find("ssm") != std::string_view::npos ||
           key.find("rope") != std::string_view::npos ||
           key.find("layer") != std::string_view::npos ||
           key.find("pattern") != std::string_view::npos ||
           key.find("block") != std::string_view::npos;
}

// Sliding-window cursor over RandomAccessSource that maps non-overlapping header chunks
// without ever mapping past the header into multi-GB weight payloads or re-reading prior chunks.
class ZeroCopyCursor {
public:
    explicit ZeroCopyCursor(platform::RandomAccessSource& src)
        : src_(src), file_size_(src.size()) {}

    [[nodiscard]] uint64_t pos() const noexcept { return pos_; }
    [[nodiscard]] uint64_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] uint64_t remaining_header_budget() const noexcept {
        const uint64_t limit = std::min<uint64_t>(file_size_, kMaxGgufHeaderBytes);
        return pos_ < limit ? (limit - pos_) : 0;
    }

    Status ensure(uint64_t needed_bytes) {
        uint64_t target_end = 0;
        if (!checked_add_u64(pos_, needed_bytes, target_end)) {
            return Status::error(StatusCode::CorruptHeader, "GGUF cursor offset overflow");
        }
        if (target_end > file_size_) {
            return Status::error(
                StatusCode::CorruptHeader,
                "Truncated GGUF header: needed " + std::to_string(target_end) +
                    " bytes, file has " + std::to_string(file_size_)
            );
        }
        if (target_end > kMaxGgufHeaderBytes) {
            return Status::error(
                StatusCode::CorruptHeader,
                "GGUF header exceeds 512 MiB safety limit"
            );
        }
        if (pos_ >= window_base_ && target_end <= window_base_ + window_.size()) {
            return Status::ok();
        }

        // Map a fresh window starting at pos_ (at least 4 MiB or aligned needed_bytes)
        const uint64_t max_avail = std::min<uint64_t>(file_size_, kMaxGgufHeaderBytes) - pos_;
        uint64_t win_len = std::max<uint64_t>(4ULL * 1024ULL * 1024ULL, needed_bytes);
        if (win_len > max_avail) {
            win_len = max_avail;
        }

        auto span_res = src_.map_slice(pos_, static_cast<size_t>(win_len));
        if (!span_res) {
            return span_res.status();
        }
        window_base_ = pos_;
        window_ = span_res.value();
        return Status::ok();
    }

    Result<uint8_t> read_u8() {
        if (auto st = ensure(1); !st) return st;
        const uint8_t v = read_u8_le(window_.data() + (pos_ - window_base_));
        pos_ += 1;
        return v;
    }

    Result<uint16_t> read_u16() {
        if (auto st = ensure(2); !st) return st;
        const uint16_t v = read_u16_le(window_.data() + (pos_ - window_base_));
        pos_ += 2;
        return v;
    }

    Result<uint32_t> read_u32() {
        if (auto st = ensure(4); !st) return st;
        const uint32_t v = read_u32_le(window_.data() + (pos_ - window_base_));
        pos_ += 4;
        return v;
    }

    Result<uint64_t> read_u64() {
        if (auto st = ensure(8); !st) return st;
        const uint64_t v = read_u64_le(window_.data() + (pos_ - window_base_));
        pos_ += 8;
        return v;
    }

    Result<float> read_f32() {
        if (auto st = ensure(4); !st) return st;
        const float v = read_f32_le(window_.data() + (pos_ - window_base_));
        pos_ += 4;
        return v;
    }

    Result<double> read_f64() {
        if (auto st = ensure(8); !st) return st;
        const double v = read_f64_le(window_.data() + (pos_ - window_base_));
        pos_ += 8;
        return v;
    }

    Result<std::string_view> read_string_view() {
        auto len_res = read_u64();
        if (!len_res) {
            return len_res.status();
        }
        const uint64_t len = len_res.value();
        if (len > kMaxStringBytes) {
            return Status::error(
                StatusCode::CorruptHeader,
                "GGUF string length exceeds 64 MiB limit (" + std::to_string(len) + ")"
            );
        }
        if (auto st = ensure(len); !st) {
            return st;
        }
        const char* ptr = reinterpret_cast<const char*>(window_.data() + (pos_ - window_base_));
        pos_ += len;
        return std::string_view(ptr, static_cast<size_t>(len));
    }

    Status skip_bytes(uint64_t count) {
        uint64_t target_end = 0;
        if (!checked_add_u64(pos_, count, target_end) ||
            target_end > file_size_ ||
            target_end > kMaxGgufHeaderBytes) {
            return Status::error(StatusCode::CorruptHeader, "GGUF skip_bytes exceeds header bounds");
        }
        pos_ = target_end;
        return Status::ok();
    }

private:
    platform::RandomAccessSource& src_;
    uint64_t file_size_ = 0;
    uint64_t window_base_ = 0;
    std::span<const std::byte> window_;
    uint64_t pos_ = 0;
};

Result<MetadataScalar> read_gguf_scalar(ZeroCopyCursor& cur, uint32_t vtype) {
    switch (vtype) {
        case GGUF_VAL_UINT8: {
            auto r = cur.read_u8();
            if (!r) return r.status();
            return MetadataScalar{static_cast<uint64_t>(r.value())};
        }
        case GGUF_VAL_INT8: {
            auto r = cur.read_u8();
            if (!r) return r.status();
            return MetadataScalar{static_cast<int64_t>(static_cast<int8_t>(r.value()))};
        }
        case GGUF_VAL_UINT16: {
            auto r = cur.read_u16();
            if (!r) return r.status();
            return MetadataScalar{static_cast<uint64_t>(r.value())};
        }
        case GGUF_VAL_INT16: {
            auto r = cur.read_u16();
            if (!r) return r.status();
            return MetadataScalar{static_cast<int64_t>(static_cast<int16_t>(r.value()))};
        }
        case GGUF_VAL_UINT32: {
            auto r = cur.read_u32();
            if (!r) return r.status();
            return MetadataScalar{static_cast<uint64_t>(r.value())};
        }
        case GGUF_VAL_INT32: {
            auto r = cur.read_u32();
            if (!r) return r.status();
            return MetadataScalar{static_cast<int64_t>(static_cast<int32_t>(r.value()))};
        }
        case GGUF_VAL_FLOAT32: {
            auto r = cur.read_f32();
            if (!r) return r.status();
            return MetadataScalar{static_cast<double>(r.value())};
        }
        case GGUF_VAL_BOOL: {
            auto r = cur.read_u8();
            if (!r) return r.status();
            if (r.value() > 1) {
                return Status::error(StatusCode::CorruptHeader, "Invalid GGUF bool value (> 1)");
            }
            return MetadataScalar{r.value() != 0};
        }
        case GGUF_VAL_STRING: {
            auto r = cur.read_string_view();
            if (!r) return r.status();
            return MetadataScalar{std::string(r.value())};
        }
        case GGUF_VAL_UINT64: {
            auto r = cur.read_u64();
            if (!r) return r.status();
            return MetadataScalar{r.value()};
        }
        case GGUF_VAL_INT64: {
            auto r = cur.read_u64();
            if (!r) return r.status();
            return MetadataScalar{static_cast<int64_t>(r.value())};
        }
        case GGUF_VAL_FLOAT64: {
            auto r = cur.read_f64();
            if (!r) return r.status();
            return MetadataScalar{r.value()};
        }
        default:
            return Status::error(
                StatusCode::CorruptHeader,
                "Unsupported GGUF scalar value type: " + std::to_string(vtype)
            );
    }
}

Status skip_gguf_value(ZeroCopyCursor& cur, uint32_t vtype, int depth) {
    if (depth > 4) {
        return Status::error(StatusCode::CorruptHeader, "GGUF nested array depth > 4");
    }
    const uint64_t fixed = fixed_scalar_size(vtype);
    if (fixed > 0) {
        return cur.skip_bytes(fixed);
    }
    if (vtype == GGUF_VAL_STRING) {
        auto sv = cur.read_string_view();
        return sv ? Status::ok() : sv.status();
    }
    if (vtype == GGUF_VAL_ARRAY) {
        auto elem_type_res = cur.read_u32();
        if (!elem_type_res) return elem_type_res.status();
        auto count_res = cur.read_u64();
        if (!count_res) return count_res.status();
        const uint32_t elem_type = elem_type_res.value();
        const uint64_t count = count_res.value();
        const uint64_t elem_fixed = fixed_scalar_size(elem_type);
        if (elem_fixed > 0) {
            uint64_t total_skip = 0;
            if (!checked_mul_u64(count, elem_fixed, total_skip)) {
                return Status::error(StatusCode::CorruptHeader, "GGUF array byte count overflow");
            }
            return cur.skip_bytes(total_skip);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (auto st = skip_gguf_value(cur, elem_type, depth + 1); !st) {
                return st;
            }
        }
        return Status::ok();
    }
    return Status::error(
        StatusCode::CorruptHeader,
        "Unknown GGUF value type: " + std::to_string(vtype)
    );
}

Result<MetadataValue> read_gguf_value(
    ZeroCopyCursor& cur,
    uint32_t vtype,
    std::string_view key,
    const ParseOptions& opts,
    int depth
) {
    if (depth > 4) {
        return Status::error(StatusCode::CorruptHeader, "GGUF nested array depth > 4");
    }
    if (vtype != GGUF_VAL_ARRAY) {
        auto sc = read_gguf_scalar(cur, vtype);
        if (!sc) {
            return sc.status();
        }
        return std::visit([](auto&& arg) -> MetadataValue { return std::move(arg); }, std::move(sc).value());
    }

    auto elem_type_res = cur.read_u32();
    if (!elem_type_res) return elem_type_res.status();
    auto count_res = cur.read_u64();
    if (!count_res) return count_res.status();

    const uint32_t elem_type = elem_type_res.value();
    const uint64_t count = count_res.value();

    MetadataArray arr;
    arr.element_type = gguf_val_type_name(elem_type);
    arr.total_count = count;

    if (elem_type == GGUF_VAL_ARRAY) {
        // Summarize nested arrays cleanly while validating every byte
        arr.truncated = (count > 0);
        for (uint64_t i = 0; i < count; ++i) {
            if (auto st = skip_gguf_value(cur, elem_type, depth + 1); !st) {
                return st;
            }
        }
        return MetadataValue{std::move(arr)};
    }

    uint64_t max_keep = opts.retain_full_arrays
                            ? count
                            : static_cast<uint64_t>(
                                  opts.max_inline_array_elements > 0 ? opts.max_inline_array_elements : 64
                              );
    if (!opts.retain_full_arrays && is_arch_critical_key(key)) {
        max_keep = std::max<uint64_t>(max_keep, 8192ULL);
    }

    const uint64_t min_elem_bytes =
        fixed_scalar_size(elem_type) > 0 ? fixed_scalar_size(elem_type) : 8ULL;
    const uint64_t max_possible_elems = cur.remaining_header_budget() / min_elem_bytes;
    if (count > max_possible_elems) {
        return Status::error(
            StatusCode::CorruptHeader,
            "GGUF array element count (" + std::to_string(count) +
                ") exceeds remaining file/header bytes"
        );
    }

    const uint64_t keep = std::min<uint64_t>(count, max_keep);
    arr.truncated = (keep < count);
    arr.elements.reserve(static_cast<size_t>(std::min<uint64_t>(keep, 65536ULL)));

    for (uint64_t i = 0; i < keep; ++i) {
        auto sc = read_gguf_scalar(cur, elem_type);
        if (!sc) {
            return sc.status();
        }
        arr.elements.push_back(std::move(sc).value());
    }

    const uint64_t remaining = count - keep;
    if (remaining > 0) {
        const uint64_t elem_fixed = fixed_scalar_size(elem_type);
        if (elem_fixed > 0) {
            uint64_t skip_bytes = 0;
            if (!checked_mul_u64(remaining, elem_fixed, skip_bytes)) {
                return Status::error(StatusCode::CorruptHeader, "GGUF array skip overflow");
            }
            if (auto st = cur.skip_bytes(skip_bytes); !st) {
                return st;
            }
        } else {
            for (uint64_t i = 0; i < remaining; ++i) {
                if (auto st = skip_gguf_value(cur, elem_type, depth + 1); !st) {
                    return st;
                }
            }
        }
    }

    return MetadataValue{std::move(arr)};
}

} // namespace

bool has_gguf_magic(std::span<const std::byte> prefix) noexcept {
    return prefix.size() >= 4 &&
           prefix[0] == std::byte{'G'} &&
           prefix[1] == std::byte{'G'} &&
           prefix[2] == std::byte{'U'} &&
           prefix[3] == std::byte{'F'};
}

Result<ModelIR> parse_gguf(
    platform::RandomAccessSource& source,
    const ParseOptions& options
) {
    if (source.size() < 24) {
        return Status::error(
            StatusCode::CorruptHeader,
            "File too small to be a valid GGUF v2/v3 header (< 24 bytes)"
        );
    }

    ZeroCopyCursor cur(source);
    if (auto st = cur.ensure(24); !st) {
        return st;
    }

    const auto m0 = cur.read_u8();
    const auto m1 = cur.read_u8();
    const auto m2 = cur.read_u8();
    const auto m3 = cur.read_u8();
    if (!m0 || !m1 || !m2 || !m3) {
        return Status::error(StatusCode::CorruptHeader, "Failed reading GGUF magic");
    }
    if (m0.value() == 'F' && m1.value() == 'U' && m2.value() == 'G' && m3.value() == 'G') {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Big-endian GGUF ('FUGG') is not supported in Phase 1"
        );
    }
    if (m0.value() != 'G' || m1.value() != 'G' || m2.value() != 'U' || m3.value() != 'F') {
        return Status::error(StatusCode::UnsupportedFormat, "Invalid GGUF magic bytes");
    }

    auto ver_res = cur.read_u32();
    if (!ver_res) return ver_res.status();
    const uint32_t version = ver_res.value();
    if (version != 2 && version != 3) {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Unsupported GGUF version " + std::to_string(version) + " (supported: v2 and v3)"
        );
    }

    auto tensor_count_res = cur.read_u64();
    if (!tensor_count_res) return tensor_count_res.status();
    auto kv_count_res = cur.read_u64();
    if (!kv_count_res) return kv_count_res.status();

    const uint64_t tensor_count = tensor_count_res.value();
    const uint64_t kv_count = kv_count_res.value();

    if (tensor_count > kMaxTensorCount || kv_count > kMaxMetadataCount) {
        return Status::error(
            StatusCode::CorruptHeader,
            "GGUF header counts exceed sanity bounds"
        );
    }

    ModelIR ir;
    ir.format = MV_FORMAT_GGUF;
    ir.format_version = version;
    ir.source_label = std::string(source.source_label());
    ir.io_backend = std::string(source.backend_name());
    ir.metadata_kv_count = kv_count;
    ir.metadata.reserve(static_cast<size_t>(std::min<uint64_t>(kv_count, 4096ULL)));
    ir.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 65536ULL)));

    uint64_t alignment = 32;

    for (uint64_t i = 0; i < kv_count; ++i) {
        auto key_sv_res = cur.read_string_view();
        if (!key_sv_res) {
            return key_sv_res.status();
        }
        // Copy key before subsequent cursor operations might remap a larger window
        std::string key(key_sv_res.value());

        auto vtype_res = cur.read_u32();
        if (!vtype_res) {
            return vtype_res.status();
        }

        auto val_res = read_gguf_value(cur, vtype_res.value(), key, options, 0);
        if (!val_res) {
            return val_res.status();
        }
        MetadataValue val = std::move(val_res).value();

        if (key == "general.architecture" && std::holds_alternative<std::string>(val)) {
            ir.architecture = std::get<std::string>(val);
        } else if (key == "general.name" && std::holds_alternative<std::string>(val)) {
            ir.model_name = std::get<std::string>(val);
        } else if (key == "general.alignment") {
            uint64_t cand = 0;
            if (std::holds_alternative<uint64_t>(val)) {
                cand = std::get<uint64_t>(val);
            } else if (std::holds_alternative<int64_t>(val) && std::get<int64_t>(val) > 0) {
                cand = static_cast<uint64_t>(std::get<int64_t>(val));
            }
            if (cand == 0 || (cand & (cand - 1)) != 0 || cand > (1ULL << 20)) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "Invalid GGUF general.alignment value: " + std::to_string(cand)
                );
            }
            alignment = cand;
        }

        ir.metadata.push_back(MetadataEntry{std::move(key), std::move(val)});
    }

    for (uint64_t t = 0; t < tensor_count; ++t) {
        auto name_sv_res = cur.read_string_view();
        if (!name_sv_res) {
            return name_sv_res.status();
        }
        std::string tname(name_sv_res.value());

        auto ndims_res = cur.read_u32();
        if (!ndims_res) {
            return ndims_res.status();
        }
        const uint32_t ndims = ndims_res.value();
        if (ndims > kMaxTensorDims) {
            return Status::error(
                StatusCode::CorruptHeader,
                "GGUF tensor '" + tname + "' has excessive dimensions: " + std::to_string(ndims)
            );
        }

        std::vector<uint64_t> dims(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            auto dim_res = cur.read_u64();
            if (!dim_res) {
                return dim_res.status();
            }
            dims[d] = dim_res.value();
        }

        auto type_res = cur.read_u32();
        if (!type_res) {
            return type_res.status();
        }
        auto offset_res = cur.read_u64();
        if (!offset_res) {
            return offset_res.status();
        }

        const auto dtype_opt = gguf_dtype_info(type_res.value());
        if (!dtype_opt) {
            return Status::error(
                StatusCode::UnsupportedFormat,
                "Unsupported GGUF tensor ggml_type " + std::to_string(type_res.value()) +
                    " on tensor '" + tname + "'"
            );
        }

        uint64_t elems = 0;
        uint64_t byte_size = 0;
        if (!compute_gguf_tensor_bytes(*dtype_opt, dims.data(), ndims, elems, byte_size)) {
            return Status::error(
                StatusCode::CorruptHeader,
                "Overflow computing byte size for GGUF tensor '" + tname + "'"
            );
        }

        TensorInfo ti;
        ti.name = std::move(tname);
        ti.dtype = std::string(dtype_opt->canonical_name);
        ti.dims = std::move(dims);
        ti.element_count = elems;
        ti.data_offset = offset_res.value();
        ti.byte_size = byte_size;
        ti.bits_per_weight = dtype_opt->bits_per_weight();
        ir.tensors.push_back(std::move(ti));
    }

    const uint64_t header_end = cur.pos();
    const uint64_t tensor_data_base = align_up_u64(header_end, alignment);

    // Validate tensor payload bounds against file size (catches truncated payloads including
    // files truncated right at tensor_data_base).
    for (auto& ti : ir.tensors) {
        uint64_t abs_off = 0;
        uint64_t abs_end = 0;
        if (!checked_add_u64(tensor_data_base, ti.data_offset, abs_off) ||
            !checked_add_u64(abs_off, ti.byte_size, abs_end)) {
            return Status::error(
                StatusCode::CorruptHeader,
                "GGUF tensor '" + ti.name + "' payload offset overflow"
            );
        }
        if (options.validate_payload_bounds && abs_end > source.size()) {
            return Status::error(
                StatusCode::CorruptHeader,
                "GGUF tensor '" + ti.name + "' payload range exceeds file size"
            );
        }
        ti.data_offset = abs_off;
    }

    ir.header_bytes_parsed = header_end;
    ir.shards.push_back(ShardInfo{
        ir.source_label,
        header_end,
        source.size(),
        static_cast<uint64_t>(ir.tensors.size())
    });
    ir.finalize_aggregates();
    return ir;
}

} // namespace mv::formats
