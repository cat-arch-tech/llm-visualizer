// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mv::graph {

struct ArchHyperParams {
    uint64_t num_layers = 0;
    uint64_t hidden_size = 0;
    uint64_t vocab_size = 0;

    // Attention / GQA / MLA
    uint64_t attention_layer_count = 0;
    uint64_t sliding_window_layer_count = 0;
    uint64_t num_attention_heads = 0;
    uint64_t num_kv_heads = 0;
    uint64_t head_dim = 0;
    uint64_t sliding_window = 0;
    bool is_mla = false;
    uint64_t kv_lora_rank = 0;
    uint64_t qk_rope_head_dim = 0;
    double rope_theta = 0.0;

    // Mixture of Experts (MoE)
    bool is_moe = false;
    uint64_t moe_layer_count = 0;
    uint64_t num_routed_experts = 0;
    uint64_t num_active_experts = 0;
    uint64_t num_shared_experts = 0;
    bool has_aux_free_bias = false;

    // Mamba-2 SSM
    uint64_t mamba_layer_count = 0;
    uint64_t ssm_n_heads = 0;
    uint64_t ssm_head_dim = 0;
    uint64_t ssm_state_size = 0;
    uint64_t ssm_conv_kernel = 0;
    uint64_t ssm_n_groups = 0;
    uint64_t ssm_inner_size = 0;

    // Gated DeltaNet / Linear Attention
    uint64_t deltanet_layer_count = 0;
    uint64_t linear_num_k_heads = 0;
    uint64_t linear_num_v_heads = 0;
    uint64_t linear_key_head_dim = 0;
    uint64_t linear_value_head_dim = 0;
    uint64_t linear_conv_kernel = 0;

    // Hybrid & Multimodal
    std::string hybrid_override_pattern;
    uint64_t full_attention_interval = 0;
    bool has_vision_encoder = false;
    bool has_audio_encoder = false;
    bool has_projector = false;

    // Diffusion (MMDiT / DiT / UNet / Diffusers pipelines)
    bool is_diffusion = false;
    uint64_t diffusion_double_layers = 0;
    uint64_t diffusion_single_layers = 0;
    uint64_t diffusion_in_channels = 0;
    uint64_t diffusion_joint_attn_dim = 0;
    uint64_t diffusion_cross_attn_dim = 0;
    bool has_vae = false;
    bool has_text_encoder = false;
};

struct GraphEdge {
    std::string from;
    std::string to;
    std::string label;
    bool is_residual = false;
};

struct GraphTensorRef {
    uint64_t tensor_index = 0;
    std::string name;
    std::string dtype;
    std::vector<uint64_t> dims;
    uint64_t parameters = 0;
    uint64_t byte_size = 0;
};

struct GraphNode {
    std::string id;
    std::string label;
    std::string op;
    std::string kind;
    std::string role;
    uint64_t repeat_count = 1;
    int64_t layer_start = -1;
    int64_t layer_end = -1;
    uint64_t total_parameters = 0;
    uint64_t active_parameters = 0;
    uint64_t byte_size = 0;
    std::vector<std::pair<std::string, std::string>> attributes;
    std::vector<GraphTensorRef> tensors;
    std::vector<GraphNode> children;
    std::vector<GraphEdge> internal_edges;
};

struct TreemapNode {
    std::string name;
    std::string full_prefix;
    uint64_t tensor_count = 0;
    uint64_t total_parameters = 0;
    uint64_t byte_size = 0;
    std::vector<TreemapNode> children;
};

struct ArchitectureGraph {
    std::string matched_rule_id;
    std::string matched_rule_name;
    std::string architecture_family;
    bool is_fallback = false;

    uint64_t total_parameters = 0;
    uint64_t active_parameters = 0;
    uint64_t total_weight_bytes = 0;

    ArchHyperParams hyperparams;
    std::vector<GraphNode> nodes;
    std::vector<GraphEdge> edges;
    std::vector<GraphNode> subgraphs;
    TreemapNode treemap_root;
};

// Serialize ArchitectureGraph (nodes, edges, subgraphs, hyperparams, treemap) to RFC 8259 JSON.
[[nodiscard]] Result<std::string> serialize_graph_to_json(
    const ArchitectureGraph& graph,
    bool pretty
);

} // namespace mv::graph
