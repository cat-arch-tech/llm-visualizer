// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "model/model_ir.hpp"
#include "platform/file_source.hpp"

#include <string_view>

namespace mv::formats {

// Inspect a local file or directory path (supports `.gguf`, single `.safetensors`,
// `model.safetensors.index.json`, or a directory containing SafeTensors + `config.json`).
[[nodiscard]] Result<ModelIR> open_local_path(
    std::string_view utf8_path,
    const ParseOptions& options = {}
);

// Inspect an arbitrary RandomAccessSource (raw buffer or OS file descriptor) using magic bytes
// and/or `options.format_hint`.
[[nodiscard]] Result<ModelIR> open_random_access_source(
    platform::RandomAccessSource& source,
    const ParseOptions& options = {}
);

} // namespace mv::formats
