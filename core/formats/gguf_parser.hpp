// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "model/model_ir.hpp"
#include "platform/file_source.hpp"

namespace mv::formats {

// Returns true if the first 4 bytes match "GGUF".
[[nodiscard]] bool has_gguf_magic(std::span<const std::byte> prefix) noexcept;

// Zero-copy GGUF v2 & v3 parser over RandomAccessSource.
// Maps only the header & tensor info directory (never maps or reads tensor weight payloads).
[[nodiscard]] Result<ModelIR> parse_gguf(
    platform::RandomAccessSource& source,
    const ParseOptions& options = {}
);

} // namespace mv::formats
