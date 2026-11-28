// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "formats/safetensors_parser.hpp"
#include "graph/memory_estimator.hpp"
#include "graph/rule_engine.hpp"

MV_TEST(memory_estimator, gqa_transformer_and_mla_kv_cache_calculations) {
    // 1. Standard Llama-3 8B GQA: 32 attn layers, 8 KV heads, head_dim=128, F16 (2B)
    // Per token = 32 * 2 (K+V) * 8 * 128 * 2 bytes = 131,072 bytes (128 KiB/token)
    // At 128K (131,072) context = 131,072 * 131,072 = 17,179,869,184 bytes (16 GiB)
    mv::ModelIR m;
    m.total_weight_bytes = 5ULL * 1024ULL * 1024ULL * 1024ULL; // 5 GiB Q4_K weights
    mv::graph::ArchHyperParams hp;
    hp.num_layers = 32;
    hp.attention_layer_count = 32;
    hp.num_attention_heads = 32;
    hp.num_kv_heads = 8;
    hp.head_dim = 128;

    mv::graph::MemoryEstimateRequest req;
    req.context_length = 131072;
    req.batch_size = 1;
    req.kv_cache_dtype = "F16";

    const auto est = mv::graph::estimate_runtime_memory(m, hp, req);
    MV_ASSERT_EQ(est.kv_bytes_per_token, 131072ULL);
    MV_ASSERT_EQ(est.kv_cache_bytes, 17179869184ULL);
    MV_ASSERT_EQ(est.recurrent_state_bytes, 0ULL);
    MV_ASSERT_EQ(est.total_vram_bytes, m.total_weight_bytes + 17179869184ULL);

    // FP8 KV cache halves KV-cache VRAM exactly
    req.kv_cache_dtype = "FP8";
    const auto est_fp8 = mv::graph::estimate_runtime_memory(m, hp, req);
    MV_ASSERT_EQ(est_fp8.kv_cache_bytes, est.kv_cache_bytes / 2ULL);

    // 2. DeepSeek MLA: 61 layers, kv_lora_rank=512, qk_rope_head_dim=64, F16 (2B)
    // Per token = 61 * (512 + 64) * 2 = 70,272 bytes/token
    mv::graph::ArchHyperParams mla_hp;
    mla_hp.num_layers = 61;
    mla_hp.attention_layer_count = 61;
    mla_hp.is_mla = true;
    mla_hp.kv_lora_rank = 512;
    mla_hp.qk_rope_head_dim = 64;

    req.context_length = 1000;
    req.kv_cache_dtype = "F16";
    const auto mla_est = mv::graph::estimate_runtime_memory(m, mla_hp, req);
    MV_ASSERT_TRUE(mla_est.uses_mla_kv_compression);
    MV_ASSERT_EQ(mla_est.kv_bytes_per_token, 70272ULL);
    MV_ASSERT_EQ(mla_est.kv_cache_bytes, 70272000ULL);
}

MV_TEST(memory_estimator, pure_mamba2_has_zero_kv_and_constant_recurrent_state) {
    mv::ModelIR m;
    m.total_weight_bytes = 14ULL * 1024ULL * 1024ULL * 1024ULL;

    mv::graph::ArchHyperParams hp;
    hp.num_layers = 64;
    hp.attention_layer_count = 0;
    hp.mamba_layer_count = 64;
    hp.ssm_n_heads = 128;
    hp.ssm_head_dim = 64;    // inner = 8192
    hp.ssm_inner_size = 8192;
    hp.ssm_state_size = 128;
    hp.ssm_conv_kernel = 4;
    hp.ssm_n_groups = 8;

    mv::graph::MemoryEstimateRequest req_1k{1024, 1, "F16", "F32"};
    mv::graph::MemoryEstimateRequest req_1m{1048576, 1, "F16", "F32"};

    const auto est_1k = mv::graph::estimate_runtime_memory(m, hp, req_1k);
    const auto est_1m = mv::graph::estimate_runtime_memory(m, hp, req_1m);

    MV_ASSERT_EQ(est_1k.kv_cache_bytes, 0ULL);
    MV_ASSERT_EQ(est_1m.kv_cache_bytes, 0ULL);
    MV_ASSERT_TRUE(est_1k.ssm_state_bytes > 0ULL);
    MV_ASSERT_TRUE(est_1k.conv_state_bytes > 0ULL);
    // Constant-size state: identical at 1K and 1M tokens!
    MV_ASSERT_EQ(est_1k.recurrent_state_bytes, est_1m.recurrent_state_bytes);
    MV_ASSERT_EQ(est_1k.total_vram_bytes, est_1m.total_vram_bytes);
}

MV_TEST(memory_estimator, hybrid_nemotronh_counts_only_attention_layers_for_kv_cache) {
    auto rules_res = mv::graph::load_rules_from_directory(MODELVIZ_DEFAULT_RULES_DIR);
    MV_ASSERT_TRUE(rules_res.is_ok());

    mv::ModelIR m;
    m.total_weight_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    MV_ASSERT_TRUE(mv::formats::attach_config_json(
        R"({"model_type":"nemotron_h","hidden_size":4096,"hybrid_override_pattern":"MEMEM*EM","num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"ssm_state_size":128,"conv_kernel":4,"mamba_num_heads":128,"mamba_head_dim":64,"n_groups":8})",
        m
    ).is_ok());

    const auto g = mv::graph::reconstruct_architecture_graph(m, rules_res.value());
    mv::graph::MemoryEstimateRequest req{32768, 1, "F16", "F32"};
    const auto est = mv::graph::estimate_runtime_memory(m, g.hyperparams, req);

    // Only 1 `*` attention layer counted for KV cache (NOT 8 total layers!)
    MV_ASSERT_EQ(est.attention_layers_counted, 1ULL);
    MV_ASSERT_EQ(est.mamba_layers_counted, 4ULL);
    // 1 attn layer * 2 (K+V) * 8 kv_heads * 128 head_dim * 2 bytes = 4096 bytes/token
    MV_ASSERT_EQ(est.kv_bytes_per_token, 4096ULL);
    MV_ASSERT_EQ(est.kv_cache_bytes, 4096ULL * 32768ULL);
    MV_ASSERT_TRUE(est.recurrent_state_bytes > 0ULL);

    auto jres = mv::graph::serialize_memory_estimate_to_json(est, false);
    MV_ASSERT_TRUE(jres.is_ok());
    MV_ASSERT_TRUE(jres.value().find("\"attention_layers_counted\":1") != std::string::npos);

    // Diffusion (Flux MMDiT) with num_attention_heads > 0 must NOT falsely report LLM KV-cache
    mv::ModelIR flux_m;
    flux_m.total_weight_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    MV_ASSERT_TRUE(mv::formats::attach_config_json(
        R"({"model_type":"flux","num_layers":19,"num_single_layers":38,"num_attention_heads":24,"attention_head_dim":128})",
        flux_m
    ).is_ok());
    const auto flux_g = mv::graph::reconstruct_architecture_graph(flux_m, rules_res.value());
    const auto flux_est = mv::graph::estimate_runtime_memory(flux_m, flux_g.hyperparams, req);
    MV_ASSERT_EQ(flux_est.attention_layers_counted, 0ULL);
    MV_ASSERT_EQ(flux_est.kv_cache_bytes, 0ULL);
}
