// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"
#include "modelviz.h"

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace mv {

struct ParseOptions {
    mv_file_backend_t file_backend = MV_FILE_BACKEND_AUTO;
    std::string format_hint;
    std::string hf_token;
    std::string hf_endpoint = "https://huggingface.co";
    uint32_t max_inline_array_elements = 64;
    bool retain_full_arrays = false;
    bool validate_payload_bounds = true;
};

using MetadataScalar = std::variant<bool, uint64_t, int64_t, double, std::string>;

struct MetadataArray {
    std::string element_type;
    uint64_t total_count = 0;
    bool truncated = false;
    std::vector<MetadataScalar> elements;
};

using MetadataValue = std::variant<bool, uint64_t, int64_t, double, std::string, MetadataArray>;

struct MetadataEntry {
    std::string key;
    MetadataValue value;
};

struct ShardInfo {
    std::string name;
    uint64_t header_bytes = 0;
    uint64_t total_file_bytes = 0; // 0 if unknown (e.g. server omitted Content-Range total)
    uint64_t tensor_count = 0;
};

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::string shard_name;
    std::vector<uint64_t> dims;
    uint64_t element_count = 0;
    uint64_t data_offset = 0;
    uint64_t byte_size = 0;
    double bits_per_weight = 0.0;
};

struct DtypeSummaryBucket {
    uint64_t tensor_count = 0;
    uint64_t element_count = 0;
    uint64_t byte_size = 0;
};

struct ModelIR {
    mv_format_t format = MV_FORMAT_UNKNOWN;
    uint32_t format_version = 0;
    std::string source_label;
    std::string io_backend;
    std::string architecture;
    std::string model_name;

    std::vector<MetadataEntry> metadata;
    std::vector<ShardInfo> shards;
    std::vector<TensorInfo> tensors;
    std::map<std::string, DtypeSummaryBucket> dtype_breakdown;

    bool has_config_json = false;
    bool config_had_nonstandard_json = false;
    size_t config_nonstandard_token_count = 0;
    std::string sanitized_config_json;

    uint64_t metadata_kv_count = 0;
    uint64_t total_parameters = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t header_bytes_parsed = 0;
    uint64_t network_requests = 0;
    uint64_t network_bytes_fetched = 0;

    void finalize_aggregates();
};

// Serialize ModelIR as deterministic RFC 8259 UTF-8 JSON.
[[nodiscard]] Result<std::string> serialize_model_to_json(const ModelIR& model, bool pretty);

} // namespace mv
