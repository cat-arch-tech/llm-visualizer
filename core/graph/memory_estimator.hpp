// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"
#include "graph/graph_ir.hpp"
#include "model/model_ir.hpp"

#include <cstdint>
#include <string>

namespace mv::graph {

struct MemoryEstimateRequest {
    uint64_t context_length = 4096; // 1K .. 1M+ tokens
    uint64_t batch_size = 1;
    std::string kv_cache_dtype = "F16"; // F16, BF16, F8_E4M3, Q8_0, Q4_0, F32
    std::string state_dtype = "F32";    // F32 (4B) or BF16/F16 (2B) for recurrent SSM/conv states
};

struct MemoryEstimate {
    uint64_t context_length = 0;
    uint64_t batch_size = 1;
    std::string kv_cache_dtype;
    std::string state_dtype;

    uint64_t static_weight_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t ssm_state_bytes = 0;
    uint64_t conv_state_bytes = 0;
    uint64_t deltanet_state_bytes = 0;
    uint64_t recurrent_state_bytes = 0; // ssm + conv + deltanet (constant w.r.t. context length)
    uint64_t total_vram_bytes = 0;

    uint64_t kv_bytes_per_token = 0;
    uint64_t attention_layers_counted = 0;
    uint64_t mamba_layers_counted = 0;
    uint64_t deltanet_layers_counted = 0;
    bool uses_mla_kv_compression = false;
};

// Compute exact static weight bytes, dynamic KV-cache bytes (counting ONLY attention layers
// and their KV heads / MLA latent dims / sliding window), and constant-size recurrent state
// bytes (Mamba-2 SSM + Conv1D + Gated DeltaNet state matrices).
[[nodiscard]] MemoryEstimate estimate_runtime_memory(
    const ModelIR& model,
    const ArchHyperParams& hp,
    const MemoryEstimateRequest& req
);

[[nodiscard]] Result<std::string> serialize_memory_estimate_to_json(
    const MemoryEstimate& est,
    bool pretty
);

} // namespace mv::graph
