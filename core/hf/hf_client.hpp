// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "model/model_ir.hpp"
#include "platform/http_client.hpp"

#include <string>
#include <string_view>

namespace mv::hf {

struct HfRepoRef {
    std::string endpoint = "https://huggingface.co";
    std::string repo_id;  // "owner/repo"
    std::string revision = "main";
};

// Parse `owner/repo`, `owner/repo@rev`, `https://huggingface.co/owner/repo[@rev]`,
// or `https://huggingface.co/owner/repo/tree/<rev>` into normalized HfRepoRef.
[[nodiscard]] Result<HfRepoRef> parse_hf_repo_ref(
    std::string_view repo_or_url,
    std::string_view default_endpoint = "https://huggingface.co"
);

// Inspect a remote Hugging Face repository over HTTPS without downloading tensor weights:
// 1. Fetch `config.json` (if present, leniently sanitizing Infinity/NaN).
// 2. Probe `model.safetensors.index.json` (sharded) or `model.safetensors` (single).
// 3. For each shard, issue `Range: bytes=0-7` -> read uint64 LE header length N ->
//    issue `Range: bytes=8-{8+N-1}` to parse ONLY the SafeTensors JSON header.
[[nodiscard]] Result<ModelIR> inspect_hf_repo(
    std::string_view repo_or_url,
    platform::HttpRangeClient& http_client,
    const ParseOptions& options = {}
);

} // namespace mv::hf
