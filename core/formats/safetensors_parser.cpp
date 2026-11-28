// SPDX-License-Identifier: AGPL-3.0-or-later

#include "formats/safetensors_parser.hpp"
#include "common/dtype.hpp"
#include "common/endian.hpp"
#include "json/json_sanitized.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace mv::formats {

namespace {

void extract_config_identity(yyjson_val* root, ModelIR& model) {
    if (root == nullptr || !yyjson_is_obj(root)) {
        return;
    }

    if (auto mt = json::get_str(yyjson_obj_get(root, "model_type")); mt && !mt->empty()) {
        model.architecture = std::string(*mt);
    } else if (yyjson_val* archs = yyjson_obj_get(root, "architectures");
               archs != nullptr && yyjson_is_arr(archs) && yyjson_arr_size(archs) > 0) {
        if (auto first = json::get_str(yyjson_arr_get_first(archs)); first && !first->empty()) {
            model.architecture = std::string(*first);
        }
    } else if (yyjson_val* text_cfg = yyjson_obj_get(root, "text_config");
               text_cfg != nullptr && yyjson_is_obj(text_cfg)) {
        if (auto tmt = json::get_str(yyjson_obj_get(text_cfg, "model_type")); tmt && !tmt->empty()) {
            model.architecture = std::string(*tmt);
        }
    }

    if (model.model_name.empty()) {
        if (auto name_path = json::get_str(yyjson_obj_get(root, "_name_or_path"));
            name_path && !name_path->empty()) {
            model.model_name = std::string(*name_path);
        }
    }
}

void try_attach_sibling_config(const SiblingFileOpener& opener, ModelIR& model) {
    if (!opener) {
        return;
    }
    auto cfg_src_res = opener("config.json");
    if (!cfg_src_res) {
        return;
    }
    auto& cfg_src = *cfg_src_res.value();
    if (cfg_src.size() == 0 || cfg_src.size() > 16ULL * 1024ULL * 1024ULL) {
        return;
    }
    auto span_res = cfg_src.map_slice(0, static_cast<size_t>(cfg_src.size()));
    if (!span_res) {
        return;
    }
    const std::string_view sv(
        reinterpret_cast<const char*>(span_res.value().data()),
        span_res.value().size()
    );
    (void)attach_config_json(sv, model);
}

Status parse_single_shard_into(
    platform::RandomAccessSource& shard_src,
    std::string_view shard_name,
    ModelIR& model
) {
    if (shard_src.size() < 8) {
        return Status::error(
            StatusCode::CorruptHeader,
            "SafeTensors file '" + std::string(shard_name) + "' is smaller than 8 bytes"
        );
    }
    auto len_span_res = shard_src.map_slice(0, 8);
    if (!len_span_res) {
        return len_span_res.status();
    }
    const uint64_t header_len = read_u64_le(len_span_res.value().data());
    if (header_len == 0 || header_len > kMaxSafeTensorsHeaderBytes) {
        return Status::error(
            StatusCode::CorruptHeader,
            "Invalid SafeTensors header size (" + std::to_string(header_len) +
                " bytes) in '" + std::string(shard_name) + "'"
        );
    }
    uint64_t header_end = 0;
    if (!checked_add_u64(8ULL, header_len, header_end) || header_end > shard_src.size()) {
        return Status::error(
            StatusCode::CorruptHeader,
            "SafeTensors header length (" + std::to_string(header_len) +
                ") exceeds file size (" + std::to_string(shard_src.size()) + ") in '" +
                std::string(shard_name) + "'"
        );
    }

    auto json_span_res = shard_src.map_slice(8, static_cast<size_t>(header_len));
    if (!json_span_res) {
        return json_span_res.status();
    }
    const std::string_view json_sv(
        reinterpret_cast<const char*>(json_span_res.value().data()),
        json_span_res.value().size()
    );

    return parse_safetensors_header_json(
        json_sv,
        shard_name,
        header_len,
        shard_src.size(),
        model
    );
}

} // namespace

Status attach_config_json(std::string_view raw_config_text, ModelIR& inout_model) {
    auto doc_res = json::parse_lenient_json(raw_config_text);
    if (!doc_res) {
        return doc_res.status();
    }
    const auto& doc = doc_res.value();
    if (doc.root() == nullptr || !yyjson_is_obj(doc.root())) {
        return Status::error(StatusCode::JsonError, "config.json root must be a JSON object");
    }

    inout_model.has_config_json = true;
    inout_model.config_had_nonstandard_json = doc.had_nonstandard_tokens();
    inout_model.config_nonstandard_token_count = doc.nonstandard_token_count();
    inout_model.sanitized_config_json = doc.sanitized_text();
    extract_config_identity(doc.root(), inout_model);
    return Status::ok();
}

Status parse_safetensors_header_json(
    std::string_view header_json,
    std::string_view shard_name,
    uint64_t header_byte_len,
    std::optional<uint64_t> total_shard_file_size,
    ModelIR& inout_model,
    bool validate_payload_bounds
) {
    constexpr size_t kMaxSafeTensorsDims = 16;

    if (header_byte_len == 0 || header_byte_len > kMaxSafeTensorsHeaderBytes) {
        return Status::error(StatusCode::CorruptHeader, "Invalid SafeTensors header length");
    }

    auto doc_res = json::parse_strict_json(header_json);
    if (!doc_res) {
        return Status::error(
            StatusCode::CorruptHeader,
            "SafeTensors JSON header parse failed in '" + std::string(shard_name) + "': " +
                doc_res.status().message()
        );
    }

    yyjson_val* root = doc_res.value().root();
    if (root == nullptr || !yyjson_is_obj(root)) {
        return Status::error(
            StatusCode::CorruptHeader,
            "SafeTensors header root is not a JSON object"
        );
    }

    const uint64_t payload_base = 8ULL + header_byte_len;
    uint64_t shard_tensors = 0;

    std::unordered_set<std::string> seen_meta_keys;
    seen_meta_keys.reserve(inout_model.metadata.size() + 8);
    for (const auto& e : inout_model.metadata) {
        seen_meta_keys.insert(e.key);
    }

    std::vector<std::pair<uint64_t, uint64_t>> byte_intervals;
    byte_intervals.reserve(yyjson_obj_size(root));

    size_t idx = 0;
    size_t max_idx = 0;
    yyjson_val* key_val = nullptr;
    yyjson_val* val = nullptr;

    yyjson_obj_foreach(root, idx, max_idx, key_val, val) {
        const std::string_view key(yyjson_get_str(key_val), yyjson_get_len(key_val));

        if (key == "__metadata__") {
            if (!yyjson_is_obj(val)) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "SafeTensors __metadata__ must be a JSON object"
                );
            }
            size_t midx = 0;
            size_t mmax = 0;
            yyjson_val* mk = nullptr;
            yyjson_val* mv_val = nullptr;
            yyjson_obj_foreach(val, midx, mmax, mk, mv_val) {
                const std::string mkey_raw(yyjson_get_str(mk), yyjson_get_len(mk));
                std::string mval_str;
                if (yyjson_is_str(mv_val)) {
                    mval_str.assign(yyjson_get_str(mv_val), yyjson_get_len(mv_val));
                } else {
                    continue;
                }
                const std::string full_key =
                    shard_name.empty() ? mkey_raw : ("__metadata__." + mkey_raw);
                if (seen_meta_keys.insert(full_key).second) {
                    inout_model.metadata.push_back(MetadataEntry{full_key, std::move(mval_str)});
                }
            }
            continue;
        }

        if (!yyjson_is_obj(val)) {
            return Status::error(
                StatusCode::CorruptHeader,
                "SafeTensors entry '" + std::string(key) + "' must be a JSON object"
            );
        }

        const auto dtype_sv = json::get_str(yyjson_obj_get(val, "dtype"));
        yyjson_val* shape_val = yyjson_obj_get(val, "shape");
        yyjson_val* offsets_val = yyjson_obj_get(val, "data_offsets");

        if (!dtype_sv || shape_val == nullptr || !yyjson_is_arr(shape_val) ||
            offsets_val == nullptr || !yyjson_is_arr(offsets_val) ||
            yyjson_arr_size(offsets_val) != 2) {
            return Status::error(
                StatusCode::CorruptHeader,
                "SafeTensors tensor '" + std::string(key) +
                    "' missing valid dtype, shape, or data_offsets"
            );
        }

        if (yyjson_arr_size(shape_val) > kMaxSafeTensorsDims) {
            return Status::error(
                StatusCode::CorruptHeader,
                "SafeTensors tensor '" + std::string(key) + "' exceeds max rank (" +
                    std::to_string(kMaxSafeTensorsDims) + ")"
            );
        }

        const auto dtype_info_opt = safetensors_dtype_info(*dtype_sv);
        if (!dtype_info_opt) {
            return Status::error(
                StatusCode::UnsupportedFormat,
                "Unsupported SafeTensors dtype '" + std::string(*dtype_sv) + "' on tensor '" +
                    std::string(key) + "'"
            );
        }

        std::vector<uint64_t> dims;
        dims.reserve(yyjson_arr_size(shape_val));
        uint64_t elem_count = 1;
        size_t sidx = 0;
        size_t smax = 0;
        yyjson_val* dim_v = nullptr;
        yyjson_arr_foreach(shape_val, sidx, smax, dim_v) {
            const auto d_opt = json::get_u64(dim_v);
            if (!d_opt) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "Invalid negative or non-integer dimension in tensor '" + std::string(key) + "'"
                );
            }
            dims.push_back(*d_opt);
            if (!checked_mul_u64(elem_count, *d_opt, elem_count)) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "Element count overflow in tensor '" + std::string(key) + "'"
                );
            }
        }

        const auto begin_opt = json::get_u64(yyjson_arr_get(offsets_val, 0));
        const auto end_opt = json::get_u64(yyjson_arr_get(offsets_val, 1));
        if (!begin_opt || !end_opt || *end_opt < *begin_opt) {
            return Status::error(
                StatusCode::CorruptHeader,
                "Invalid data_offsets in tensor '" + std::string(key) + "'"
            );
        }

        const uint64_t slice_bytes = *end_opt - *begin_opt;

        // Verify data_offsets match expected byte size for dtype & shape
        uint64_t expected_bytes = 0;
        if (elem_count > 0) {
            uint64_t padded_elems = 0;
            if (!checked_add_u64(elem_count, dtype_info_opt->block_size - 1, padded_elems) ||
                !checked_mul_u64(
                    padded_elems / dtype_info_opt->block_size,
                    dtype_info_opt->type_size,
                    expected_bytes
                )) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "Overflow validating byte size for tensor '" + std::string(key) + "'"
                );
            }
        }
        if (slice_bytes != expected_bytes) {
            return Status::error(
                StatusCode::CorruptHeader,
                "SafeTensors data_offsets size (" + std::to_string(slice_bytes) +
                    ") does not match shape*dtype (" + std::to_string(expected_bytes) +
                    ") for tensor '" + std::string(key) + "'"
            );
        }

        uint64_t abs_begin = 0;
        uint64_t abs_end = 0;
        if (!checked_add_u64(payload_base, *begin_opt, abs_begin) ||
            !checked_add_u64(payload_base, *end_opt, abs_end)) {
            return Status::error(StatusCode::CorruptHeader, "Overflow in SafeTensors file offset");
        }
        if (validate_payload_bounds && total_shard_file_size.has_value() &&
            abs_end > *total_shard_file_size) {
            return Status::error(
                StatusCode::CorruptHeader,
                "SafeTensors tensor '" + std::string(key) + "' offset exceeds file size"
            );
        }

        if (slice_bytes > 0) {
            byte_intervals.emplace_back(*begin_opt, *end_opt);
        }

        TensorInfo ti;
        ti.name = std::string(key);
        ti.dtype = std::string(dtype_info_opt->canonical_name);
        ti.shard_name = std::string(shard_name);
        ti.dims = std::move(dims);
        ti.element_count = elem_count;
        ti.data_offset = abs_begin;
        ti.byte_size = slice_bytes;
        ti.bits_per_weight = dtype_info_opt->bits_per_weight();
        inout_model.tensors.push_back(std::move(ti));
        ++shard_tensors;
    }

    // Reject overlapping data_offsets within the same shard (forbidden by SafeTensors spec)
    if (byte_intervals.size() > 1) {
        std::sort(byte_intervals.begin(), byte_intervals.end());
        for (size_t k = 1; k < byte_intervals.size(); ++k) {
            if (byte_intervals[k].first < byte_intervals[k - 1].second) {
                return Status::error(
                    StatusCode::CorruptHeader,
                    "Overlapping SafeTensors data_offsets detected in '" +
                        std::string(shard_name) + "'"
                );
            }
        }
    }

    inout_model.header_bytes_parsed += payload_base;
    inout_model.shards.push_back(ShardInfo{
        std::string(shard_name),
        payload_base,
        total_shard_file_size.value_or(0),
        shard_tensors
    });
    return Status::ok();
}

Result<ModelIR> parse_safetensors_single(
    platform::RandomAccessSource& source,
    const SiblingFileOpener& sibling_opener
) {
    ModelIR model;
    model.format = MV_FORMAT_SAFETENSORS_SINGLE;
    model.format_version = 1;
    model.source_label = std::string(source.source_label());
    model.io_backend = std::string(source.backend_name());

    if (auto st = parse_single_shard_into(source, source.source_label(), model); !st) {
        return st;
    }

    try_attach_sibling_config(sibling_opener, model);
    model.metadata_kv_count = model.metadata.size();
    model.finalize_aggregates();
    return model;
}

Result<ModelIR> parse_safetensors_sharded_index(
    platform::RandomAccessSource& index_source,
    const SiblingFileOpener& sibling_opener
) {
    if (!sibling_opener) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Sharded SafeTensors index requires a sibling shard file opener"
        );
    }
    if (index_source.size() == 0 || index_source.size() > 64ULL * 1024ULL * 1024ULL) {
        return Status::error(StatusCode::CorruptHeader, "Invalid model.safetensors.index.json size");
    }

    auto index_span_res = index_source.map_slice(0, static_cast<size_t>(index_source.size()));
    if (!index_span_res) {
        return index_span_res.status();
    }
    const std::string_view index_sv(
        reinterpret_cast<const char*>(index_span_res.value().data()),
        index_span_res.value().size()
    );

    // Fast-path zero-copy strict JSON parse for large model.safetensors.index.json files
    auto doc_res = json::parse_strict_json(index_sv);
    if (!doc_res) {
        doc_res = json::parse_lenient_json(index_sv);
    }
    if (!doc_res) {
        return doc_res.status();
    }
    yyjson_val* root = doc_res.value().root();
    if (root == nullptr || !yyjson_is_obj(root)) {
        return Status::error(
            StatusCode::CorruptHeader,
            "model.safetensors.index.json root must be an object"
        );
    }

    yyjson_val* weight_map = yyjson_obj_get(root, "weight_map");
    if (weight_map == nullptr || !yyjson_is_obj(weight_map)) {
        return Status::error(
            StatusCode::CorruptHeader,
            "model.safetensors.index.json missing 'weight_map' object"
        );
    }

    ModelIR model;
    model.format = MV_FORMAT_SAFETENSORS_SHARDED;
    model.format_version = 1;
    model.source_label = std::string(index_source.source_label());
    model.io_backend = std::string(index_source.backend_name());
    model.header_bytes_parsed = index_source.size();

    if (yyjson_val* meta = yyjson_obj_get(root, "metadata"); meta != nullptr && yyjson_is_obj(meta)) {
        size_t midx = 0;
        size_t mmax = 0;
        yyjson_val* mk = nullptr;
        yyjson_val* mv_v = nullptr;
        yyjson_obj_foreach(meta, midx, mmax, mk, mv_v) {
            const std::string key = "index.metadata." + std::string(yyjson_get_str(mk), yyjson_get_len(mk));
            if (auto u = json::get_u64(mv_v)) {
                model.metadata.push_back(MetadataEntry{key, *u});
            } else if (auto d = json::get_number_or_inf_nan(mv_v)) {
                model.metadata.push_back(MetadataEntry{key, *d});
            } else if (auto s = json::get_str(mv_v)) {
                model.metadata.push_back(MetadataEntry{key, std::string(*s)});
            }
        }
    }

    // Collect unique shard filenames in sorted deterministic order
    std::set<std::string> unique_shards;
    size_t widx = 0;
    size_t wmax = 0;
    yyjson_val* wk = nullptr;
    yyjson_val* wv = nullptr;
    yyjson_obj_foreach(weight_map, widx, wmax, wk, wv) {
        const auto shard_sv = json::get_str(wv);
        if (!shard_sv || shard_sv->empty()) {
            return Status::error(
                StatusCode::CorruptHeader,
                "Invalid non-string shard filename in weight_map"
            );
        }
        unique_shards.insert(std::string(*shard_sv));
    }

    if (unique_shards.empty()) {
        return Status::error(
            StatusCode::CorruptHeader,
            "model.safetensors.index.json has empty weight_map"
        );
    }

    for (const auto& shard_file : unique_shards) {
        auto shard_src_res = sibling_opener(shard_file);
        if (!shard_src_res) {
            return shard_src_res.status();
        }
        if (auto st = parse_single_shard_into(*shard_src_res.value(), shard_file, model); !st) {
            return st;
        }
    }

    try_attach_sibling_config(sibling_opener, model);
    model.metadata_kv_count = model.metadata.size();
    model.finalize_aggregates();
    return model;
}

} // namespace mv::formats
