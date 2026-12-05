// SPDX-License-Identifier: AGPL-3.0-or-later

#include "graph/memory_estimator.hpp"
#include "common/dtype.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace mv::graph {

namespace {

double bytes_per_element_for_cache_dtype(std::string_view dtype_str) noexcept {
    std::string upper(dtype_str);
    std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    if (upper == "F32" || upper == "FP32") return 4.0;
    if (upper == "F16" || upper == "FP16" || upper == "BF16") return 2.0;
    if (upper == "FP8" || upper == "F8_E4M3" || upper == "F8_E5M2" || upper == "I8") {
        return 1.0;
    }
    if (upper == "Q8_0") {
        return 34.0 / 32.0; // Q8_0 = 34 bytes / 32 elements (1.0625 bytes/elem)
    }
    if (upper == "Q4_0" || upper == "Q4_K" || upper == "F4" || upper == "INT4") {
        return 0.5625; // Q4_0 = 18 bytes / 32 elements = 0.5625 bytes/elem
    }
    if (auto info = safetensors_dtype_info(upper)) {
        return info->bits_per_weight() / 8.0;
    }
    return 2.0; // Default F16
}

} // namespace

MemoryEstimate estimate_runtime_memory(
    const ModelIR& model,
    const ArchHyperParams& hp,
    const MemoryEstimateRequest& req
) {
    MemoryEstimate est;
    est.context_length = req.context_length;
    est.batch_size = req.batch_size > 0 ? req.batch_size : 1ULL;
    est.kv_cache_dtype = req.kv_cache_dtype.empty() ? "F16" : req.kv_cache_dtype;
    est.state_dtype = req.state_dtype.empty() ? "F32" : req.state_dtype;
    est.static_weight_bytes = model.total_weight_bytes;

    const double kv_bpe = bytes_per_element_for_cache_dtype(est.kv_cache_dtype);
    const double st_bpe = bytes_per_element_for_cache_dtype(est.state_dtype);

    // Determine effective layer counts (fallback to num_layers for standard transformers if
    // attention_layer_count wasn't explicitly set by a hybrid rule; never apply to non-autoregressive diffusion)
    uint64_t attn_layers = hp.attention_layer_count;
    if (!hp.is_diffusion && attn_layers == 0 && hp.mamba_layer_count == 0 &&
        hp.deltanet_layer_count == 0 && hp.num_attention_heads > 0 && hp.num_layers > 0) {
        attn_layers = hp.num_layers;
    }
    est.attention_layers_counted = attn_layers;
    est.mamba_layers_counted = hp.mamba_layer_count;
    est.deltanet_layers_counted = hp.deltanet_layer_count;
    est.uses_mla_kv_compression = hp.is_mla && hp.kv_lora_rank > 0;

    // 1. Dynamic KV-Cache VRAM (ONLY attention layers!)
    if (attn_layers > 0 && est.context_length > 0) {
        const uint64_t effective_ctx =
            (hp.sliding_window > 0 && hp.sliding_window < est.context_length)
                ? hp.sliding_window
                : est.context_length;

        double per_token_per_layer_elems = 0.0;
        if (est.uses_mla_kv_compression) {
            // MLA caches compressed latent c_KV (kv_lora_rank) + decoupled RoPE key (qk_rope_head_dim)
            per_token_per_layer_elems =
                static_cast<double>(hp.kv_lora_rank + hp.qk_rope_head_dim);
        } else {
            const uint64_t kv_heads =
                hp.num_kv_heads > 0 ? hp.num_kv_heads : hp.num_attention_heads;
            const uint64_t hdim =
                hp.head_dim > 0
                    ? hp.head_dim
                    : (hp.num_attention_heads > 0 ? (hp.hidden_size / hp.num_attention_heads) : 0);
            // 2 tensors (K + V) * num_kv_heads * head_dim
            per_token_per_layer_elems = 2.0 * static_cast<double>(kv_heads) * static_cast<double>(hdim);
        }

        const double bytes_per_tok =
            static_cast<double>(est.batch_size) *
            static_cast<double>(attn_layers) *
            per_token_per_layer_elems *
            kv_bpe;

        est.kv_bytes_per_token = static_cast<uint64_t>(std::llround(bytes_per_tok));
        est.kv_cache_bytes = static_cast<uint64_t>(
            std::llround(bytes_per_tok * static_cast<double>(effective_ctx))
        );
    }

    // 2. Constant-Size Recurrent State for Mamba-2 SSM layers (independent of context_length)
    if (hp.mamba_layer_count > 0) {
        const uint64_t inner = hp.ssm_inner_size > 0
                                   ? hp.ssm_inner_size
                                   : (hp.ssm_n_heads * hp.ssm_head_dim);
        const uint64_t state_n = hp.ssm_state_size > 0 ? hp.ssm_state_size : 128ULL;
        const uint64_t conv_k = hp.ssm_conv_kernel > 1 ? hp.ssm_conv_kernel : 4ULL;
        const uint64_t n_groups = hp.ssm_n_groups > 0 ? hp.ssm_n_groups : 1ULL;

        // SSM state per layer: inner_size (= n_heads * head_dim) * state_size
        const double ssm_bytes =
            static_cast<double>(est.batch_size) *
            static_cast<double>(hp.mamba_layer_count) *
            static_cast<double>(inner) *
            static_cast<double>(state_n) *
            st_bpe;

        // Causal Conv1D rolling buffer per layer: (inner + 2 * n_groups * state_size) * (conv_k - 1)
        const uint64_t conv_channels = inner + 2ULL * n_groups * state_n;
        const double conv_bytes =
            static_cast<double>(est.batch_size) *
            static_cast<double>(hp.mamba_layer_count) *
            static_cast<double>(conv_channels) *
            static_cast<double>(conv_k - 1ULL) *
            st_bpe;

        est.ssm_state_bytes = static_cast<uint64_t>(std::llround(ssm_bytes));
        est.conv_state_bytes += static_cast<uint64_t>(std::llround(conv_bytes));
    }

    // 3. Constant-Size Recurrent State for Gated DeltaNet layers
    if (hp.deltanet_layer_count > 0) {
        const uint64_t v_heads =
            hp.linear_num_v_heads > 0 ? hp.linear_num_v_heads : hp.num_attention_heads;
        const uint64_t k_heads =
            hp.linear_num_k_heads > 0 ? hp.linear_num_k_heads : v_heads;
        const uint64_t k_dim = hp.linear_key_head_dim > 0 ? hp.linear_key_head_dim : 128ULL;
        const uint64_t v_dim = hp.linear_value_head_dim > 0 ? hp.linear_value_head_dim : 128ULL;
        const uint64_t conv_k = hp.linear_conv_kernel > 1 ? hp.linear_conv_kernel : 4ULL;

        // Recurrent state matrix per layer: v_heads * k_dim * v_dim
        const double delta_state =
            static_cast<double>(est.batch_size) *
            static_cast<double>(hp.deltanet_layer_count) *
            static_cast<double>(v_heads) *
            static_cast<double>(k_dim) *
            static_cast<double>(v_dim) *
            st_bpe;

        // Short Conv1D buffer over Q, K, V: (2 * k_heads * k_dim + v_heads * v_dim) * (conv_k - 1)
        const uint64_t conv_ch = (2ULL * k_heads * k_dim) + (v_heads * v_dim);
        const double delta_conv =
            static_cast<double>(est.batch_size) *
            static_cast<double>(hp.deltanet_layer_count) *
            static_cast<double>(conv_ch) *
            static_cast<double>(conv_k - 1ULL) *
            st_bpe;

        est.deltanet_state_bytes = static_cast<uint64_t>(std::llround(delta_state));
        est.conv_state_bytes += static_cast<uint64_t>(std::llround(delta_conv));
    }

    est.recurrent_state_bytes =
        est.ssm_state_bytes + est.conv_state_bytes + est.deltanet_state_bytes;
    est.total_vram_bytes =
        est.static_weight_bytes + est.kv_cache_bytes + est.recurrent_state_bytes;

    return est;
}

} // namespace mv::graph
