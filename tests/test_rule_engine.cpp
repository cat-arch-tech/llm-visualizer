// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "formats/safetensors_parser.hpp"
#include "graph/rule_engine.hpp"
#include "model/model_ir.hpp"

#include <string>
#include <vector>

namespace {

mv::TensorInfo make_tensor(
    std::string name,
    std::string dtype,
    std::vector<uint64_t> dims,
    uint64_t bytes_per_elem = 2
) {
    mv::TensorInfo t;
    t.name = std::move(name);
    t.dtype = std::move(dtype);
    t.dims = std::move(dims);
    uint64_t elems = 1;
    for (uint64_t d : t.dims) elems *= d;
    t.element_count = elems;
    t.byte_size = elems * bytes_per_elem;
    t.bits_per_weight = static_cast<double>(bytes_per_elem * 8);
    return t;
}

mv::graph::RuleSet load_default_rules() {
    auto res = mv::graph::load_rules_from_directory(MODELVIZ_DEFAULT_RULES_DIR);
    MV_ASSERT_TRUE(res.is_ok());
    MV_ASSERT_TRUE(res.value().rules.size() >= 7);
    return std::move(res).value();
}

} // namespace

MV_TEST(rule_engine, dense_gqa_transformer_collapses_layers) {
    const auto rules = load_default_rules();
    mv::ModelIR m;
    m.architecture = "llama";
    m.model_name = "Llama-3-8B";
    MV_ASSERT_TRUE(mv::formats::attach_config_json(
        R"({"model_type":"llama","hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128})",
        m
    ).is_ok());

    m.tensors.push_back(make_tensor("model.embed_tokens.weight", "BF16", {128256, 4096}));
    for (int l = 0; l < 32; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        m.tensors.push_back(make_tensor(p + "input_layernorm.weight", "BF16", {4096}));
        m.tensors.push_back(make_tensor(p + "self_attn.q_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_tensor(p + "self_attn.k_proj.weight", "BF16", {1024, 4096}));
        m.tensors.push_back(make_tensor(p + "self_attn.v_proj.weight", "BF16", {1024, 4096}));
        m.tensors.push_back(make_tensor(p + "self_attn.o_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_tensor(p + "post_attention_layernorm.weight", "BF16", {4096}));
        m.tensors.push_back(make_tensor(p + "mlp.gate_proj.weight", "BF16", {14336, 4096}));
        m.tensors.push_back(make_tensor(p + "mlp.up_proj.weight", "BF16", {14336, 4096}));
        m.tensors.push_back(make_tensor(p + "mlp.down_proj.weight", "BF16", {4096, 14336}));
    }
    m.tensors.push_back(make_tensor("model.norm.weight", "BF16", {4096}));
    m.tensors.push_back(make_tensor("lm_head.weight", "BF16", {128256, 4096}));
    m.finalize_aggregates();

    const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
    MV_ASSERT_FALSE(g.is_fallback);
    MV_ASSERT_EQ(g.matched_rule_id, "transformer_dense_gqa_mla");
    MV_ASSERT_EQ(g.hyperparams.attention_layer_count, 32ULL);
    MV_ASSERT_EQ(g.nodes.size(), static_cast<size_t>(4)); // embedding, 32x group, final_norm, lm_head
    MV_ASSERT_EQ(g.nodes[1].repeat_count, 32ULL);
    MV_ASSERT_EQ(g.active_parameters, g.total_parameters);
}

MV_TEST(rule_engine, moe_transformer_computes_total_vs_active_params_and_shared_experts) {
    const auto rules = load_default_rules();
    mv::ModelIR m;
    m.architecture = "deepseek_v3";
    MV_ASSERT_TRUE(mv::formats::attach_config_json(
        R"({"model_type":"deepseek_v3","hidden_size":2048,"num_hidden_layers":2,"num_attention_heads":16,"kv_lora_rank":512,"qk_rope_head_dim":64,"n_routed_experts":8,"num_experts_per_tok":2,"n_shared_experts":1})",
        m
    ).is_ok());

    m.tensors.push_back(make_tensor("model.embed_tokens.weight", "BF16", {1000, 2048}));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        m.tensors.push_back(make_tensor(p + "self_attn.kv_a_proj_with_mqa.weight", "BF16", {576, 2048}));
        m.tensors.push_back(make_tensor(p + "mlp.gate.weight", "F32", {8, 2048}, 4));
        m.tensors.push_back(make_tensor(p + "mlp.gate.e_score_correction_bias", "F32", {8}, 4));
        m.tensors.push_back(make_tensor(p + "mlp.shared_experts.gate_proj.weight", "BF16", {1024, 2048}));
        for (int e = 0; e < 8; ++e) {
            m.tensors.push_back(make_tensor(
                p + "mlp.experts." + std::to_string(e) + ".gate_proj.weight", "BF16", {1024, 2048}
            ));
        }
    }
    m.finalize_aggregates();

    const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
    MV_ASSERT_FALSE(g.is_fallback);
    MV_ASSERT_EQ(g.matched_rule_id, "transformer_moe");
    MV_ASSERT_TRUE(g.hyperparams.is_moe);
    MV_ASSERT_TRUE(g.hyperparams.is_mla);
    MV_ASSERT_TRUE(g.hyperparams.has_aux_free_bias);
    MV_ASSERT_EQ(g.hyperparams.num_shared_experts, 1ULL);

    // Total routed expert params = 2 layers * 8 experts * (1024*2048) = 33,554,432
    // Active routed expert params (top-2 of 8 = 25%) = 8,388,608
    // Difference must equal 75% of routed experts = 25,165,824
    MV_ASSERT_EQ(g.total_parameters - g.active_parameters, 25165824ULL);
}

MV_TEST(rule_engine, pure_mamba2_and_hybrid_nemotronh_and_qwen3_5) {
    const auto rules = load_default_rules();

    // 1. Pure Mamba-2 (e.g. Mamba-Codestral-7B with Infinity in config)
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"mamba2","hidden_size":4096,"num_hidden_layers":64,"state_size":128,"conv_kernel":4,"num_heads":128,"head_dim":64,"time_step_limit":[0.0, Infinity]})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("backbone.embeddings.weight", "BF16", {32768, 4096}));
        m.tensors.push_back(make_tensor("backbone.layers.0.mixer.in_proj.weight", "BF16", {16768, 4096}));
        m.tensors.push_back(make_tensor("backbone.layers.0.mixer.conv1d.weight", "BF16", {8448, 1, 4}));
        m.tensors.push_back(make_tensor("backbone.layers.0.mixer.A_log", "F32", {128}, 4));
        m.tensors.push_back(make_tensor("backbone.layers.0.mixer.out_proj.weight", "BF16", {4096, 8192}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_EQ(g.matched_rule_id, "mamba2_pure");
        MV_ASSERT_EQ(g.hyperparams.mamba_layer_count, 64ULL);
        MV_ASSERT_EQ(g.hyperparams.attention_layer_count, 0ULL);
    }

    // 2. Hybrid NemotronH (`MEMEM*EM` = 4 Mamba-2, 3 MoE, 1 Global Attention + MTP)
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"nemotron_h","hidden_size":4096,"hybrid_override_pattern":"MEMEM*EM","num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"n_routed_experts":128,"num_experts_per_tok":6,"ssm_state_size":128,"conv_kernel":4,"mamba_num_heads":128,"mamba_head_dim":64})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("backbone.embeddings.weight", "BF16", {131072, 4096}));
        m.tensors.push_back(make_tensor("backbone.layers.0.mixer.in_proj.weight", "BF16", {8192, 4096}));
        m.tensors.push_back(make_tensor("backbone.layers.5.mixer.q_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_tensor("mtp.layers.0.mixer.q_proj.weight", "BF16", {4096, 4096}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_EQ(g.matched_rule_id, "hybrid_nemotron_h");
        MV_ASSERT_EQ(g.hyperparams.mamba_layer_count, 4ULL);
        MV_ASSERT_EQ(g.hyperparams.moe_layer_count, 3ULL);
        MV_ASSERT_EQ(g.hyperparams.attention_layer_count, 1ULL);
        MV_ASSERT_EQ(g.subgraphs.size(), static_cast<size_t>(1)); // MTP head subgraph
        MV_ASSERT_EQ(g.subgraphs[0].id, "mtp_head");
    }

    // 3. Hybrid Qwen3.5 (16 layers = 4x [3x Gated DeltaNet -> 1x Gated Attention])
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"qwen3_5","hidden_size":4096,"num_hidden_layers":16,"full_attention_interval":4,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("model.embed_tokens.weight", "BF16", {151936, 4096}));
        m.tensors.push_back(make_tensor("model.layers.0.linear_attn.in_proj_qkvz.weight", "BF16", {8192, 4096}));
        m.tensors.push_back(make_tensor("model.layers.3.self_attn.q_proj.weight", "BF16", {4096, 4096}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_EQ(g.matched_rule_id, "hybrid_qwen3_5");
        MV_ASSERT_EQ(g.hyperparams.deltanet_layer_count, 12ULL);
        MV_ASSERT_EQ(g.hyperparams.attention_layer_count, 4ULL);
        // Collapsed macro-cycle node has repeat_count == 4
        MV_ASSERT_EQ(g.nodes[1].op, "macro_cycle");
        MV_ASSERT_EQ(g.nodes[1].repeat_count, 4ULL);
    }
}

MV_TEST(rule_engine, multimodal_subgraphs_and_unknown_fallback_and_custom_json_rule) {
    const auto rules = load_default_rules();

    // 1. Multimodal VLM: Vision + Audio + Projector + Llama backbone
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"qwen2_5_vl","vision_config":{"depth":24},"text_config":{"model_type":"qwen2","hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4}})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("visual.blocks.0.attn.qkv.weight", "BF16", {3072, 1024}));
        m.tensors.push_back(make_tensor("audio_tower.layers.0.fc1.weight", "BF16", {2048, 1024}));
        m.tensors.push_back(make_tensor("multi_modal_projector.linear_1.weight", "BF16", {2048, 1024}));
        m.tensors.push_back(make_tensor("model.embed_tokens.weight", "BF16", {32000, 2048}));
        m.tensors.push_back(make_tensor("model.layers.0.self_attn.q_proj.weight", "BF16", {2048, 2048}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_EQ(g.matched_rule_id, "multimodal_vlm");
        MV_ASSERT_TRUE(g.hyperparams.has_vision_encoder);
        MV_ASSERT_TRUE(g.hyperparams.has_audio_encoder);
        MV_ASSERT_TRUE(g.hyperparams.has_projector);
        MV_ASSERT_EQ(g.subgraphs.size(), static_cast<size_t>(3));
    }

    // 2. Unknown Architecture Graceful Fallback -> prefix-clustered module tree + treemap
    {
        mv::ModelIR m;
        m.architecture = "exotic_experimental_net_v9";
        m.tensors.push_back(make_tensor("encoder.stage0.conv.weight", "F32", {64, 3, 3, 3}, 4));
        m.tensors.push_back(make_tensor("encoder.stage1.conv.weight", "F32", {128, 64, 3, 3}, 4));
        m.tensors.push_back(make_tensor("decoder.head.weight", "F32", {10, 128}, 4));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_TRUE(g.is_fallback);
        MV_ASSERT_EQ(g.matched_rule_id, "fallback_prefix_tree");
        MV_ASSERT_EQ(g.treemap_root.children.size(), static_cast<size_t>(2)); // encoder, decoder
        MV_ASSERT_EQ(g.nodes.size(), static_cast<size_t>(2));

        // Serialize to strict JSON and verify it succeeds
        auto jres = mv::graph::serialize_graph_to_json(g, false);
        MV_ASSERT_TRUE(jres.is_ok());
        MV_ASSERT_TRUE(jres.value().find("\"treemap\"") != std::string::npos);
    }

    // 3. Hot-pluggable custom external JSON rule without recompiling C++
    {
        auto custom_rule_res = mv::graph::parse_rule_json(R"({
            "id": "custom_rwkv9",
            "name": "Custom External RWKV-9 Rule",
            "family": "rnn",
            "priority": 95,
            "match": { "arch_patterns": ["rwkv9"] },
            "layer_pattern": { "mode": "uniform", "block": "rwkv_block" },
            "block_templates": {
                "rwkv_block": {
                    "label": "RWKV-9 Time/Channel Mix",
                    "kind": "rwkv",
                    "subnodes": [
                        { "id": "tmix", "label": "TimeMix", "op": "rnn", "role": "Recurrent mixer", "tensor_match": ["time_mix"] }
                    ],
                    "edges": []
                }
            }
        })");
        MV_ASSERT_TRUE(custom_rule_res.is_ok());
        mv::graph::RuleSet custom_rs;
        custom_rs.rules.push_back(std::move(custom_rule_res).value());

        mv::ModelIR m;
        m.architecture = "rwkv9";
        m.tensors.push_back(make_tensor("blocks.0.time_mix.weight", "BF16", {1024, 1024}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, custom_rs);
        MV_ASSERT_FALSE(g.is_fallback);
        MV_ASSERT_EQ(g.matched_rule_id, "custom_rwkv9");
    }
}

MV_TEST(rule_engine, diffusion_mmdit_flux_and_unet_sdxl_pipelines) {
    const auto rules = load_default_rules();

    // 1. Flux MMDiT Diffusers pipeline (VAE + 2 Text Encoders + 19x Double + 38x Single)
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"flux","num_layers":19,"num_single_layers":38,"in_channels":64,"joint_attention_dim":4096})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("transformer.x_embedder.weight", "BF16", {3072, 64}));
        m.tensors.push_back(make_tensor("transformer.transformer_blocks.0.attn.to_q.weight", "BF16", {3072, 3072}));
        m.tensors.push_back(make_tensor("transformer.single_transformer_blocks.0.proj_mlp.weight", "BF16", {12288, 3072}));
        m.tensors.push_back(make_tensor("transformer.proj_out.weight", "BF16", {64, 3072}));
        m.tensors.push_back(make_tensor("vae.decoder.conv_in.weight", "BF16", {512, 16, 3, 3}));
        m.tensors.push_back(make_tensor("text_encoder.text_model.embeddings.weight", "BF16", {49408, 768}));
        m.tensors.push_back(make_tensor("text_encoder_2.encoder.block.0.weight", "BF16", {4096, 4096}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_FALSE(g.is_fallback);
        MV_ASSERT_EQ(g.matched_rule_id, "diffusion_mmdit");
        MV_ASSERT_TRUE(g.hyperparams.is_diffusion);
        MV_ASSERT_TRUE(g.hyperparams.has_vae);
        MV_ASSERT_TRUE(g.hyperparams.has_text_encoder);
        MV_ASSERT_EQ(g.hyperparams.diffusion_double_layers, 19ULL);
        MV_ASSERT_EQ(g.hyperparams.diffusion_single_layers, 38ULL);
        MV_ASSERT_EQ(g.subgraphs.size(), static_cast<size_t>(3)); // vae, text_encoder, text_encoder_2
        MV_ASSERT_EQ(g.nodes.size(), static_cast<size_t>(4));     // cond, double, single, final_out
    }

    // 2. SDXL UNet Diffusers pipeline (Down + Mid + Up with skip connection + VAE)
    {
        mv::ModelIR m;
        MV_ASSERT_TRUE(mv::formats::attach_config_json(
            R"({"model_type":"unet","down_block_types":["DownBlock2D","CrossAttnDownBlock2D"],"up_block_types":["CrossAttnUpBlock2D","UpBlock2D"],"cross_attention_dim":2048})",
            m
        ).is_ok());
        m.tensors.push_back(make_tensor("unet.conv_in.weight", "F16", {320, 4, 3, 3}));
        m.tensors.push_back(make_tensor("unet.down_blocks.0.resnets.0.conv1.weight", "F16", {320, 320, 3, 3}));
        m.tensors.push_back(make_tensor("unet.down_blocks.1.attentions.0.proj_in.weight", "F16", {640, 640}));
        m.tensors.push_back(make_tensor("unet.mid_block.resnets.0.conv1.weight", "F16", {1280, 1280, 3, 3}));
        m.tensors.push_back(make_tensor("unet.up_blocks.0.resnets.0.conv1.weight", "F16", {1280, 2560, 3, 3}));
        m.tensors.push_back(make_tensor("unet.up_blocks.1.upsamplers.0.conv.weight", "F16", {320, 320, 3, 3}));
        m.tensors.push_back(make_tensor("unet.conv_out.weight", "F16", {4, 320, 3, 3}));
        m.tensors.push_back(make_tensor("vae.encoder.conv_in.weight", "F16", {128, 3, 3, 3}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_FALSE(g.is_fallback);
        MV_ASSERT_EQ(g.matched_rule_id, "diffusion_unet");
        MV_ASSERT_TRUE(g.hyperparams.is_diffusion);
        MV_ASSERT_TRUE(g.hyperparams.has_vae);
        MV_ASSERT_EQ(g.subgraphs.size(), static_cast<size_t>(1)); // vae
        MV_ASSERT_EQ(g.nodes.size(), static_cast<size_t>(5));     // conv_in, down, mid, up, conv_out
    }

    // 3. LLM whose model_name contains "Edit" / "Taiwan" must NOT falsely match diffusion "dit" / "wan"
    {
        mv::ModelIR m;
        m.architecture = "llama";
        m.model_name = "Llama-3-CodeEdit-Taiwan-Edition";
        m.tensors.push_back(make_tensor("model.layers.0.self_attn.q_proj.weight", "BF16", {1024, 1024}));
        m.finalize_aggregates();

        const auto g = mv::graph::reconstruct_architecture_graph(m, rules);
        MV_ASSERT_EQ(g.matched_rule_id, "transformer_dense_gqa_mla");
    }
}
