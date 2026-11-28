// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "model/model_ir.hpp"
#include "platform/file_source.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace mv::formats {

constexpr uint64_t kMaxSafeTensorsHeaderBytes = 100ULL * 1024ULL * 1024ULL; // 100 MiB spec cap

using SiblingFileOpener =
    std::function<Result<std::unique_ptr<platform::RandomAccessSource>>(std::string_view relative_name)>;

// Parse a SafeTensors JSON header directly from its UTF-8 JSON payload [8, 8+N) and append
// tensors / __metadata__ into `inout_model`. Used by both local mmap/stdio and remote HF Range!
[[nodiscard]] Status parse_safetensors_header_json(
    std::string_view header_json,
    std::string_view shard_name,
    uint64_t header_byte_len,
    std::optional<uint64_t> total_shard_file_size,
    ModelIR& inout_model,
    bool validate_payload_bounds = true
);

// Parse a single local/buffer .safetensors source (maps ONLY [0, 8+N), never weights),
// plus optional sibling config.json if `sibling_opener` is provided.
[[nodiscard]] Result<ModelIR> parse_safetensors_single(
    platform::RandomAccessSource& source,
    const SiblingFileOpener& sibling_opener = nullptr
);

// Parse a sharded `model.safetensors.index.json` source, opening only the header of each unique
// shard via `sibling_opener`, plus optional sibling `config.json`.
[[nodiscard]] Result<ModelIR> parse_safetensors_sharded_index(
    platform::RandomAccessSource& index_source,
    const SiblingFileOpener& sibling_opener
);

// Parse and attach a lenient `config.json` text (handling Mamba2Config Infinity/NaN) onto `inout_model`.
[[nodiscard]] Status attach_config_json(std::string_view raw_config_text, ModelIR& inout_model);

} // namespace mv::formats
