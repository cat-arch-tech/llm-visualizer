// SPDX-License-Identifier: AGPL-3.0-or-later

#include "model/model_ir.hpp"
#include "common/endian.hpp"
#include "yyjson.h"

#include <cmath>
#include <cstdlib>

namespace mv {

namespace {

const char* format_to_cstr(mv_format_t fmt) noexcept {
    switch (fmt) {
        case MV_FORMAT_GGUF: return "gguf";
        case MV_FORMAT_SAFETENSORS_SINGLE: return "safetensors";
        case MV_FORMAT_SAFETENSORS_SHARDED: return "safetensors_sharded";
        case MV_FORMAT_HF_REMOTE_SAFETENSORS: return "hf_remote_safetensors";
        default: return "unknown";
    }
}

yyjson_mut_val* scalar_to_yyjson(yyjson_mut_doc* doc, const MetadataScalar& sc) {
    return std::visit(
        [doc](const auto& v) -> yyjson_mut_val* {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, bool>) {
                return yyjson_mut_bool(doc, v);
            } else if constexpr (std::is_same_v<T, uint64_t>) {
                return yyjson_mut_uint(doc, v);
            } else if constexpr (std::is_same_v<T, int64_t>) {
                return yyjson_mut_sint(doc, v);
            } else if constexpr (std::is_same_v<T, double>) {
                if (std::isnan(v)) {
                    return yyjson_mut_str(doc, "NaN");
                }
                if (std::isinf(v)) {
                    return yyjson_mut_str(doc, v < 0 ? "-Infinity" : "Infinity");
                }
                return yyjson_mut_real(doc, v);
            } else if constexpr (std::is_same_v<T, std::string>) {
                return yyjson_mut_strncpy(doc, v.data(), v.size());
            }
        },
        sc
    );
}

yyjson_mut_val* metadata_value_to_yyjson(yyjson_mut_doc* doc, const MetadataValue& val) {
    return std::visit(
        [doc](const auto& v) -> yyjson_mut_val* {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, MetadataArray>) {
                yyjson_mut_val* obj = yyjson_mut_obj(doc);
                yyjson_mut_obj_add_strncpy(
                    doc, obj, "element_type", v.element_type.data(), v.element_type.size()
                );
                yyjson_mut_obj_add_uint(doc, obj, "total_count", v.total_count);
                yyjson_mut_obj_add_bool(doc, obj, "truncated", v.truncated);
                yyjson_mut_val* arr = yyjson_mut_arr(doc);
                for (const auto& elem : v.elements) {
                    yyjson_mut_arr_append(arr, scalar_to_yyjson(doc, elem));
                }
                yyjson_mut_obj_add_val(doc, obj, "values", arr);
                return obj;
            } else {
                return scalar_to_yyjson(doc, MetadataScalar{v});
            }
        },
        val
    );
}

} // namespace

void ModelIR::finalize_aggregates() {
    total_parameters = 0;
    total_weight_bytes = 0;
    dtype_breakdown.clear();

    for (const auto& t : tensors) {
        uint64_t next_params = 0;
        if (checked_add_u64(total_parameters, t.element_count, next_params)) {
            total_parameters = next_params;
        }
        uint64_t next_bytes = 0;
        if (checked_add_u64(total_weight_bytes, t.byte_size, next_bytes)) {
            total_weight_bytes = next_bytes;
        }

        auto& bucket = dtype_breakdown[t.dtype];
        ++bucket.tensor_count;
        uint64_t next_bucket_elems = 0;
        if (checked_add_u64(bucket.element_count, t.element_count, next_bucket_elems)) {
            bucket.element_count = next_bucket_elems;
        }
        uint64_t next_bucket_bytes = 0;
        if (checked_add_u64(bucket.byte_size, t.byte_size, next_bucket_bytes)) {
            bucket.byte_size = next_bucket_bytes;
        }
    }

    if (metadata_kv_count == 0) {
        metadata_kv_count = metadata.size();
    }
}

Result<std::string> serialize_model_to_json(const ModelIR& model, bool pretty) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (doc == nullptr) {
        return Status::error(StatusCode::OutOfMemory, "Failed to allocate yyjson_mut_doc");
    }

    yyjson_mut_val* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_obj_add_str(doc, root, "format", format_to_cstr(model.format));
    yyjson_mut_obj_add_uint(doc, root, "format_version", model.format_version);
    yyjson_mut_obj_add_strncpy(
        doc, root, "source", model.source_label.data(), model.source_label.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "io_backend", model.io_backend.data(), model.io_backend.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "architecture", model.architecture.data(), model.architecture.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "model_name", model.model_name.data(), model.model_name.size()
    );

    // Summary statistics
    yyjson_mut_val* stats = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_uint(doc, stats, "tensor_count", model.tensors.size());
    yyjson_mut_obj_add_uint(doc, stats, "shard_count", model.shards.size());
    yyjson_mut_obj_add_uint(doc, stats, "metadata_kv_count", model.metadata_kv_count);
    yyjson_mut_obj_add_uint(doc, stats, "total_parameters", model.total_parameters);
    yyjson_mut_obj_add_uint(doc, stats, "total_weight_bytes", model.total_weight_bytes);
    yyjson_mut_obj_add_uint(doc, stats, "header_bytes_parsed", model.header_bytes_parsed);
    yyjson_mut_obj_add_uint(doc, stats, "network_requests", model.network_requests);
    yyjson_mut_obj_add_uint(doc, stats, "network_bytes_fetched", model.network_bytes_fetched);
    yyjson_mut_obj_add_bool(doc, stats, "has_config_json", model.has_config_json);
    yyjson_mut_obj_add_bool(
        doc, stats, "config_had_nonstandard_json", model.config_had_nonstandard_json
    );
    yyjson_mut_obj_add_val(doc, root, "summary", stats);

    // Dtype breakdown
    yyjson_mut_val* dtypes_obj = yyjson_mut_obj(doc);
    for (const auto& [dtype_name, bucket] : model.dtype_breakdown) {
        yyjson_mut_val* b = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_uint(doc, b, "tensor_count", bucket.tensor_count);
        yyjson_mut_obj_add_uint(doc, b, "parameter_count", bucket.element_count);
        yyjson_mut_obj_add_uint(doc, b, "byte_size", bucket.byte_size);
        yyjson_mut_val* k = yyjson_mut_strncpy(doc, dtype_name.data(), dtype_name.size());
        yyjson_mut_obj_add(dtypes_obj, k, b);
    }
    yyjson_mut_obj_add_val(doc, root, "dtype_distribution", dtypes_obj);

    // Shards
    yyjson_mut_val* shards_arr = yyjson_mut_arr(doc);
    for (const auto& s : model.shards) {
        yyjson_mut_val* so = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_strncpy(doc, so, "name", s.name.data(), s.name.size());
        yyjson_mut_obj_add_uint(doc, so, "header_bytes", s.header_bytes);
        yyjson_mut_obj_add_uint(doc, so, "total_file_bytes", s.total_file_bytes);
        yyjson_mut_obj_add_uint(doc, so, "tensor_count", s.tensor_count);
        yyjson_mut_arr_append(shards_arr, so);
    }
    yyjson_mut_obj_add_val(doc, root, "shards", shards_arr);

    // Metadata KV pairs
    yyjson_mut_val* meta_obj = yyjson_mut_obj(doc);
    for (const auto& entry : model.metadata) {
        yyjson_mut_val* k = yyjson_mut_strncpy(doc, entry.key.data(), entry.key.size());
        yyjson_mut_obj_add(meta_obj, k, metadata_value_to_yyjson(doc, entry.value));
    }
    yyjson_mut_obj_add_val(doc, root, "metadata", meta_obj);

    // Embedded config.json (parsed from sanitized RFC 8259 string if present)
    if (model.has_config_json && !model.sanitized_config_json.empty()) {
        yyjson_doc* cfg_doc = yyjson_read(
            model.sanitized_config_json.data(),
            model.sanitized_config_json.size(),
            YYJSON_READ_NOFLAG
        );
        if (cfg_doc != nullptr) {
            yyjson_mut_val* cfg_copy = yyjson_val_mut_copy(doc, yyjson_doc_get_root(cfg_doc));
            yyjson_doc_free(cfg_doc);
            if (cfg_copy != nullptr) {
                yyjson_mut_obj_add_val(doc, root, "config", cfg_copy);
            }
        }
    }

    // Tensors
    yyjson_mut_val* tensors_arr = yyjson_mut_arr(doc);
    for (const auto& t : model.tensors) {
        yyjson_mut_val* to = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_strncpy(doc, to, "name", t.name.data(), t.name.size());
        yyjson_mut_obj_add_strncpy(doc, to, "dtype", t.dtype.data(), t.dtype.size());
        if (!t.shard_name.empty()) {
            yyjson_mut_obj_add_strncpy(
                doc, to, "shard", t.shard_name.data(), t.shard_name.size()
            );
        }
        yyjson_mut_val* shape_arr = yyjson_mut_arr(doc);
        for (uint64_t d : t.dims) {
            yyjson_mut_arr_append(shape_arr, yyjson_mut_uint(doc, d));
        }
        yyjson_mut_obj_add_val(doc, to, "shape", shape_arr);
        yyjson_mut_obj_add_uint(doc, to, "parameters", t.element_count);
        yyjson_mut_obj_add_uint(doc, to, "data_offset", t.data_offset);
        yyjson_mut_obj_add_uint(doc, to, "byte_size", t.byte_size);
        yyjson_mut_obj_add_real(doc, to, "bits_per_weight", t.bits_per_weight);
        yyjson_mut_arr_append(tensors_arr, to);
    }
    yyjson_mut_obj_add_val(doc, root, "tensors", tensors_arr);

    const yyjson_write_flag flags = pretty ? YYJSON_WRITE_PRETTY_TWO_SPACES : YYJSON_WRITE_NOFLAG;
    size_t out_len = 0;
    yyjson_write_err werr{};
    char* json_cstr = yyjson_mut_write_opts(doc, flags, nullptr, &out_len, &werr);
    yyjson_mut_doc_free(doc);

    if (json_cstr == nullptr) {
        return Status::error(
            StatusCode::JsonError,
            werr.msg != nullptr ? werr.msg : "Failed to serialize ModelIR JSON"
        );
    }
    std::string result(json_cstr, out_len);
    std::free(json_cstr);
    return result;
}

} // namespace mv
