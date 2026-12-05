// SPDX-License-Identifier: AGPL-3.0-or-later

#include "ui_app.hpp"

#include "formats/loader.hpp"
#include "formats/safetensors_parser.hpp"
#include "hf/hf_client.hpp"
#include "platform/http_client.hpp"

#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace mv::gui {

namespace {

std::string format_bytes(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= (1ULL << 40)) {
        oss << (static_cast<double>(bytes) / static_cast<double>(1ULL << 40)) << " TiB";
    } else if (bytes >= (1ULL << 30)) {
        oss << (static_cast<double>(bytes) / static_cast<double>(1ULL << 30)) << " GiB";
    } else if (bytes >= (1ULL << 20)) {
        oss << (static_cast<double>(bytes) / static_cast<double>(1ULL << 20)) << " MiB";
    } else if (bytes >= (1ULL << 10)) {
        oss << (static_cast<double>(bytes) / static_cast<double>(1ULL << 10)) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

std::string format_params(uint64_t params) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (params >= 1000000000000ULL) {
        oss << (static_cast<double>(params) / 1e12) << "T";
    } else if (params >= 1000000000ULL) {
        oss << (static_cast<double>(params) / 1e9) << "B";
    } else if (params >= 1000000ULL) {
        oss << (static_cast<double>(params) / 1e6) << "M";
    } else if (params >= 1000ULL) {
        oss << (static_cast<double>(params) / 1e3) << "K";
    } else {
        oss << params;
    }
    return oss.str();
}

std::string format_shape(const std::vector<uint64_t>& dims) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << dims[i];
    }
    oss << "]";
    return oss.str();
}

bool contains_ci(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > hay.size()) return false;
    const auto it = std::search(
        hay.begin(),
        hay.end(),
        needle.begin(),
        needle.end(),
        [](unsigned char a, unsigned char b) noexcept {
            return std::tolower(a) == std::tolower(b);
        }
    );
    return it != hay.end();
}

ImVec4 col_accent(bool is_light) noexcept {
    return is_light ? ImVec4(0.03f, 0.50f, 0.65f, 1.0f) : ImVec4(0.02f, 0.78f, 0.90f, 1.0f);
}

ImVec4 col_active(bool is_light) noexcept {
    return is_light ? ImVec4(0.02f, 0.52f, 0.32f, 1.0f) : ImVec4(0.15f, 0.88f, 0.58f, 1.0f);
}

ImVec4 col_dtype(bool is_light) noexcept {
    return is_light ? ImVec4(0.05f, 0.45f, 0.68f, 1.0f) : ImVec4(0.40f, 0.88f, 0.96f, 1.0f);
}

ImVec4 kind_color(std::string_view kind) {
    if (kind == "mamba2") return ImVec4(0.06f, 0.73f, 0.51f, 1.0f);
    if (kind == "gated_deltanet" || kind == "hybrid_cycle") return ImVec4(0.02f, 0.71f, 0.83f, 1.0f);
    if (kind == "moe" || kind == "moe_transformer") return ImVec4(0.96f, 0.62f, 0.04f, 1.0f);
    if (kind == "attention" || kind == "transformer") return ImVec4(0.39f, 0.40f, 0.95f, 1.0f);
    if (kind == "diffusion_dit") return ImVec4(0.95f, 0.45f, 0.09f, 1.0f);
    if (kind == "diffusion_unet") return ImVec4(0.85f, 0.56f, 0.02f, 1.0f);
    if (kind == "vae" || kind == "vision_encoder" || kind == "audio_encoder" || kind == "projector") {
        return ImVec4(0.90f, 0.25f, 0.58f, 1.0f);
    }
    if (kind == "text_encoder" || kind == "embedding" || kind == "head") {
        return ImVec4(0.55f, 0.36f, 0.96f, 1.0f);
    }
    return ImVec4(0.42f, 0.49f, 0.61f, 1.0f);
}

TensorInfo make_demo_tensor(
    std::string name,
    std::string dtype,
    std::vector<uint64_t> dims,
    uint64_t bpe = 2
) {
    TensorInfo t;
    t.name = std::move(name);
    t.dtype = std::move(dtype);
    t.dims = std::move(dims);
    uint64_t elems = 1;
    for (uint64_t d : t.dims) elems *= d;
    t.element_count = elems;
    t.byte_size = elems * bpe;
    t.bits_per_weight = static_cast<double>(bpe * 8);
    return t;
}

const graph::GraphNode* find_node_recursive(const graph::GraphNode& node, std::string_view id) {
    if (node.id == id) return &node;
    for (const auto& c : node.children) {
        if (const auto* hit = find_node_recursive(c, id)) return hit;
    }
    return nullptr;
}

std::string metadata_value_to_string(const MetadataValue& v) {
    return std::visit(
        [](const auto& val) -> std::string {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::is_same_v<T, bool>) {
                return val ? "true" : "false";
            } else if constexpr (std::is_same_v<T, uint64_t>) {
                return std::to_string(val);
            } else if constexpr (std::is_same_v<T, int64_t>) {
                return std::to_string(val);
            } else if constexpr (std::is_same_v<T, double>) {
                std::ostringstream oss;
                oss << val;
                return oss.str();
            } else if constexpr (std::is_same_v<T, std::string>) {
                return val;
            } else if constexpr (std::is_same_v<T, MetadataArray>) {
                return "[" + val.element_type + " x " + std::to_string(val.total_count) +
                       (val.truncated ? " (preview)]" : "]");
            }
        },
        v
    );
}

} // namespace

ModelVizUiApp::ModelVizUiApp(UiPlatformCallbacks callbacks)
    : callbacks_(std::move(callbacks)) {
    const std::string rdir = callbacks_.rules_dir_utf8.empty() ? "rules" : callbacks_.rules_dir_utf8;
    if (auto rs = graph::load_rules_from_directory(rdir)) {
        ruleset_ = std::move(rs).value();
    }
    load_demo_preset(0);
}

ModelVizUiApp::~ModelVizUiApp() {
    if (worker_.joinable()) {
        worker_.join();
    }
    volatile char* p = hf_token_input_;
    for (size_t i = 0; i < sizeof(hf_token_input_); ++i) {
        p[i] = '\0';
    }
}

void ModelVizUiApp::rebuild_tensor_filter() {
    filtered_tensor_indices_.clear();
    filtered_tensor_indices_.reserve(model_.tensors.size());
    const std::string active_dtype =
        (selected_dtype_idx_ >= 0 &&
         selected_dtype_idx_ < static_cast<int>(dtype_filter_items_.size()))
            ? dtype_filter_items_[static_cast<size_t>(selected_dtype_idx_)]
            : "ALL";
    for (size_t i = 0; i < model_.tensors.size(); ++i) {
        const auto& t = model_.tensors[i];
        if (active_dtype != "ALL" && t.dtype != active_dtype) continue;
        if (tensor_search_[0] != '\0' && !contains_ci(t.name, tensor_search_)) continue;
        filtered_tensor_indices_.push_back(i);
    }
}

void ModelVizUiApp::apply_theme(UiTheme theme) {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 5.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 5.0f;
    style.FramePadding = ImVec2(8.0f, 5.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);
    style.WindowPadding = ImVec2(12.0f, 10.0f);

    if (theme == UiTheme::Light) {
        ImGui::StyleColorsLight();
        auto& c = style.Colors;
        c[ImGuiCol_Text] = ImVec4(0.06f, 0.09f, 0.16f, 1.0f);
        c[ImGuiCol_TextDisabled] = ImVec4(0.39f, 0.45f, 0.55f, 1.0f);
        c[ImGuiCol_WindowBg] = ImVec4(0.953f, 0.965f, 0.984f, 1.0f);
        c[ImGuiCol_ChildBg] = ImVec4(1.000f, 1.000f, 1.000f, 1.0f);
        c[ImGuiCol_PopupBg] = ImVec4(1.000f, 1.000f, 1.000f, 0.98f);
        c[ImGuiCol_Border] = ImVec4(0.800f, 0.843f, 0.902f, 1.0f);
        c[ImGuiCol_FrameBg] = ImVec4(0.945f, 0.960f, 0.980f, 1.0f);
        c[ImGuiCol_FrameBgHovered] = ImVec4(0.885f, 0.918f, 0.965f, 1.0f);
        c[ImGuiCol_FrameBgActive] = ImVec4(0.820f, 0.875f, 0.955f, 1.0f);
        c[ImGuiCol_Header] = ImVec4(0.865f, 0.905f, 0.985f, 1.0f);
        c[ImGuiCol_HeaderHovered] = ImVec4(0.790f, 0.855f, 0.975f, 1.0f);
        c[ImGuiCol_HeaderActive] = ImVec4(0.700f, 0.790f, 0.960f, 1.0f);
        c[ImGuiCol_Button] = ImVec4(0.895f, 0.922f, 0.968f, 1.0f);
        c[ImGuiCol_ButtonHovered] = ImVec4(0.815f, 0.865f, 0.955f, 1.0f);
        c[ImGuiCol_ButtonActive] = ImVec4(0.720f, 0.790f, 0.935f, 1.0f);
        c[ImGuiCol_Tab] = ImVec4(0.895f, 0.920f, 0.960f, 1.0f);
        c[ImGuiCol_TabHovered] = ImVec4(0.815f, 0.870f, 0.975f, 1.0f);
        c[ImGuiCol_TabSelected] = ImVec4(0.760f, 0.840f, 0.990f, 1.0f);
        c[ImGuiCol_TableHeaderBg] = ImVec4(0.925f, 0.945f, 0.975f, 1.0f);
        c[ImGuiCol_TableRowBgAlt] = ImVec4(0.975f, 0.982f, 0.992f, 1.0f);
        return;
    }

    ImGui::StyleColorsDark();
    auto& c = style.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.043f, 0.063f, 0.125f, 1.0f);
    c[ImGuiCol_ChildBg] = ImVec4(0.067f, 0.094f, 0.173f, 1.0f);
    c[ImGuiCol_FrameBg] = ImVec4(0.095f, 0.135f, 0.240f, 1.0f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.145f, 0.200f, 0.340f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(0.180f, 0.240f, 0.420f, 0.85f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.240f, 0.320f, 0.560f, 0.90f);
    c[ImGuiCol_Button] = ImVec4(0.240f, 0.280f, 0.560f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.350f, 0.400f, 0.780f, 1.0f);
    c[ImGuiCol_Tab] = ImVec4(0.080f, 0.115f, 0.210f, 1.0f);
    c[ImGuiCol_TabHovered] = ImVec4(0.250f, 0.320f, 0.620f, 1.0f);
    c[ImGuiCol_TabSelected] = ImVec4(0.320f, 0.360f, 0.760f, 1.0f);
    c[ImGuiCol_Border] = ImVec4(0.150f, 0.205f, 0.350f, 1.0f);
}

void ModelVizUiApp::get_clear_color(float out_rgba[4]) const noexcept {
    if (theme_ == UiTheme::Light) {
        out_rgba[0] = 0.953f;
        out_rgba[1] = 0.965f;
        out_rgba[2] = 0.984f;
        out_rgba[3] = 1.0f;
    } else {
        out_rgba[0] = 0.043f;
        out_rgba[1] = 0.063f;
        out_rgba[2] = 0.125f;
        out_rgba[3] = 1.0f;
    }
}

void ModelVizUiApp::load_demo_preset(int preset_idx) {
    ModelIR m;
    m.format = MV_FORMAT_SAFETENSORS_SHARDED;
    m.format_version = 1;
    m.io_backend = "built-in-demo";

    if (preset_idx == 0) {
        m.model_name = "Nemotron-H Hybrid (Demo)";
        m.source_label = "demo://nvidia/Nemotron-H-Hybrid";
        (void)formats::attach_config_json(
            R"({"model_type":"nemotron_h","hidden_size":4096,"hybrid_override_pattern":"MEMEM*EM","num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"n_routed_experts":128,"num_experts_per_tok":6,"n_shared_experts":1,"ssm_state_size":128,"conv_kernel":4,"mamba_num_heads":128,"mamba_head_dim":64,"n_groups":8,"time_step_limit":[0.0, Infinity]})",
            m
        );
        m.tensors.push_back(make_demo_tensor("backbone.embeddings.weight", "BF16", {131072, 4096}));
        for (int l : {0, 2, 4, 7}) {
            const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
            m.tensors.push_back(make_demo_tensor(p + "in_proj.weight", "BF16", {16768, 4096}));
            m.tensors.push_back(make_demo_tensor(p + "conv1d.weight", "BF16", {10240, 1, 4}));
            m.tensors.push_back(make_demo_tensor(p + "A_log", "F32", {128}, 4));
            m.tensors.push_back(make_demo_tensor(p + "out_proj.weight", "BF16", {4096, 8192}));
        }
        for (int l : {1, 3, 6}) {
            const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
            m.tensors.push_back(make_demo_tensor(p + "gate.weight", "F32", {128, 4096}, 4));
            m.tensors.push_back(make_demo_tensor(p + "gate.e_score_correction_bias", "F32", {128}, 4));
            m.tensors.push_back(make_demo_tensor(p + "shared_experts.up_proj.weight", "BF16", {4096, 4096}));
            m.tensors.push_back(make_demo_tensor(p + "experts.0.up_proj.weight", "BF16", {128, 1536, 4096}));
        }
        m.tensors.push_back(make_demo_tensor("backbone.layers.5.mixer.q_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_demo_tensor("backbone.layers.5.mixer.k_proj.weight", "BF16", {1024, 4096}));
        m.tensors.push_back(make_demo_tensor("backbone.layers.5.mixer.v_proj.weight", "BF16", {1024, 4096}));
        m.tensors.push_back(make_demo_tensor("backbone.layers.5.mixer.o_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_demo_tensor("mtp.layers.0.mixer.q_proj.weight", "BF16", {4096, 4096}));
        m.tensors.push_back(make_demo_tensor("backbone.norm_f.weight", "BF16", {4096}));
        m.tensors.push_back(make_demo_tensor("lm_head.weight", "BF16", {131072, 4096}));
    } else if (preset_idx == 1) {
        m.model_name = "Qwen3.5 Hybrid 3x DeltaNet -> 1x Attn (Demo)";
        m.source_label = "demo://Qwen/Qwen3.5-Hybrid";
        (void)formats::attach_config_json(
            R"({"model_type":"qwen3_5","hidden_size":4096,"num_hidden_layers":16,"full_attention_interval":4,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4})",
            m
        );
        m.tensors.push_back(make_demo_tensor("model.embed_tokens.weight", "BF16", {151936, 4096}));
        for (int l = 0; l < 16; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            if (l % 4 == 3) {
                m.tensors.push_back(make_demo_tensor(p + "self_attn.q_proj.weight", "BF16", {8192, 4096}));
                m.tensors.push_back(make_demo_tensor(p + "self_attn.k_proj.weight", "BF16", {512, 4096}));
                m.tensors.push_back(make_demo_tensor(p + "self_attn.v_proj.weight", "BF16", {512, 4096}));
                m.tensors.push_back(make_demo_tensor(p + "self_attn.o_proj.weight", "BF16", {4096, 4096}));
            } else {
                m.tensors.push_back(make_demo_tensor(p + "linear_attn.in_proj_qkvz.weight", "BF16", {12288, 4096}));
                m.tensors.push_back(make_demo_tensor(p + "linear_attn.conv1d.weight", "BF16", {8192, 1, 4}));
                m.tensors.push_back(make_demo_tensor(p + "linear_attn.A_log", "F32", {32}, 4));
                m.tensors.push_back(make_demo_tensor(p + "linear_attn.out_proj.weight", "BF16", {4096, 4096}));
            }
            m.tensors.push_back(make_demo_tensor(p + "mlp.gate_proj.weight", "BF16", {11008, 4096}));
            m.tensors.push_back(make_demo_tensor(p + "mlp.down_proj.weight", "BF16", {4096, 11008}));
        }
        m.tensors.push_back(make_demo_tensor("model.norm.weight", "BF16", {4096}));
        m.tensors.push_back(make_demo_tensor("lm_head.weight", "BF16", {151936, 4096}));
    } else if (preset_idx == 2) {
        m.model_name = "Mamba-Codestral-7B Pure SSM (Demo)";
        m.source_label = "demo://mistralai/Mamba-Codestral-7B-v0.1";
        (void)formats::attach_config_json(
            R"({"model_type":"mamba2","hidden_size":4096,"num_hidden_layers":64,"state_size":128,"conv_kernel":4,"num_heads":128,"head_dim":64,"n_groups":8,"time_step_limit":[0.0, Infinity]})",
            m
        );
        m.tensors.push_back(make_demo_tensor("backbone.embeddings.weight", "BF16", {32768, 4096}));
        for (int l = 0; l < 4; ++l) {
            const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
            m.tensors.push_back(make_demo_tensor(p + "in_proj.weight", "BF16", {16768, 4096}));
            m.tensors.push_back(make_demo_tensor(p + "conv1d.weight", "BF16", {10240, 1, 4}));
            m.tensors.push_back(make_demo_tensor(p + "A_log", "F32", {128}, 4));
            m.tensors.push_back(make_demo_tensor(p + "out_proj.weight", "BF16", {4096, 8192}));
        }
        m.tensors.push_back(make_demo_tensor("backbone.norm_f.weight", "BF16", {4096}));
        m.tensors.push_back(make_demo_tensor("lm_head.weight", "BF16", {32768, 4096}));
    } else {
        m.model_name = "FLUX.1-dev Diffusers Pipeline (Demo)";
        m.source_label = "demo://black-forest-labs/FLUX.1-dev";
        (void)formats::attach_config_json(
            R"({"_class_name":"FluxTransformer2DModel","model_type":"flux","num_layers":19,"num_single_layers":38,"in_channels":64,"joint_attention_dim":4096,"pooled_projection_dim":768,"guidance_embeds":true,"num_attention_heads":24,"attention_head_dim":128})",
            m
        );
        m.tensors.push_back(make_demo_tensor("transformer.x_embedder.weight", "BF16", {3072, 64}));
        m.tensors.push_back(make_demo_tensor("transformer.time_text_embed.timestep_embedder.linear_1.weight", "BF16", {3072, 256}));
        m.tensors.push_back(make_demo_tensor("transformer.context_embedder.weight", "BF16", {3072, 4096}));
        for (int l = 0; l < 19; ++l) {
            const std::string p = "transformer.transformer_blocks." + std::to_string(l) + ".";
            m.tensors.push_back(make_demo_tensor(p + "norm1.linear.weight", "BF16", {18432, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "attn.to_q.weight", "BF16", {3072, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "attn.add_q_proj.weight", "BF16", {3072, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "ff.net.0.proj.weight", "BF16", {12288, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "ff_context.net.0.proj.weight", "BF16", {12288, 3072}));
        }
        for (int l = 0; l < 38; ++l) {
            const std::string p = "transformer.single_transformer_blocks." + std::to_string(l) + ".";
            m.tensors.push_back(make_demo_tensor(p + "norm.linear.weight", "BF16", {9216, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "proj_mlp.weight", "BF16", {12288, 3072}));
            m.tensors.push_back(make_demo_tensor(p + "proj_out.weight", "BF16", {3072, 15360}));
        }
        m.tensors.push_back(make_demo_tensor("transformer.proj_out.weight", "BF16", {64, 3072}));
        m.tensors.push_back(make_demo_tensor("vae.decoder.conv_in.weight", "BF16", {512, 16, 3, 3}));
        m.tensors.push_back(make_demo_tensor("text_encoder.text_model.embeddings.token_embedding.weight", "BF16", {49408, 768}));
        m.tensors.push_back(make_demo_tensor("text_encoder_2.encoder.block.0.layer.0.SelfAttention.q.weight", "BF16", {4096, 4096}));
    }

    m.finalize_aggregates();
    model_ = std::move(m);
    graph_ = graph::reconstruct_architecture_graph(model_, ruleset_);
    treemap_path_.clear();
    expanded_nodes_.clear();
    selected_node_id_ = graph_.nodes.size() > 1 ? graph_.nodes[1].id : (graph_.nodes.empty() ? "" : graph_.nodes[0].id);

    dtype_filter_items_.clear();
    dtype_filter_items_.push_back("ALL");
    for (const auto& [k, _] : model_.dtype_breakdown) {
        dtype_filter_items_.push_back(k);
    }
    selected_dtype_idx_ = 0;
    rebuild_tensor_filter();
    error_banner_.clear();
    status_banner_ = "Loaded demo preset (zero network traffic). Open a local .gguf/.safetensors or HF repo anytime.";
}

void ModelVizUiApp::open_local_async(std::string utf8_path) {
    if (loading_.load()) return;
    if (worker_.joinable()) worker_.join();

    std::snprintf(path_input_, sizeof(path_input_), "%s", utf8_path.c_str());
    loading_.store(true);
    error_banner_.clear();
    status_banner_ = "Inspecting local model (zero-copy header mapping)...";

    worker_ = std::thread([this, p = std::move(utf8_path)]() {
        AsyncLoadResult out;
        auto res = formats::open_local_path(p);
        if (!res) {
            out.success = false;
            out.error_message = res.status().message();
        } else {
            out.success = true;
            out.model = std::move(res).value();
            out.graph = graph::reconstruct_architecture_graph(out.model, ruleset_);
        }
        std::lock_guard<std::mutex> lk(result_mutex_);
        pending_result_ = std::move(out);
        loading_.store(false);
    });
}

void ModelVizUiApp::open_hf_async(std::string repo_or_url, std::string hf_token) {
    if (loading_.load()) return;
    if (worker_.joinable()) worker_.join();

    loading_.store(true);
    error_banner_.clear();
    status_banner_ = "Fetching remote Hugging Face headers via HTTPS Range (bytes=0-7 -> 8..8+N-1)...";

    worker_ = std::thread([this, repo = std::move(repo_or_url), tok = std::move(hf_token)]() {
        AsyncLoadResult out;
        auto http_res = platform::create_default_http_client();
        if (!http_res) {
            out.success = false;
            out.error_message = http_res.status().message();
        } else {
            ParseOptions opts;
            opts.hf_token = tok;
            auto res = hf::inspect_hf_repo(repo, *http_res.value(), opts);
            if (!res) {
                out.success = false;
                out.error_message = res.status().message();
            } else {
                out.success = true;
                out.model = std::move(res).value();
                out.graph = graph::reconstruct_architecture_graph(out.model, ruleset_);
            }
        }
        std::lock_guard<std::mutex> lk(result_mutex_);
        pending_result_ = std::move(out);
        loading_.store(false);
    });
}

void ModelVizUiApp::poll_async_result() {
    std::lock_guard<std::mutex> lk(result_mutex_);
    if (!pending_result_.has_value()) return;
    AsyncLoadResult res = std::move(*pending_result_);
    pending_result_.reset();

    if (!res.success) {
        error_banner_ = res.error_message;
        status_banner_.clear();
        return;
    }

    model_ = std::move(res.model);
    graph_ = std::move(res.graph);
    treemap_path_.clear();
    expanded_nodes_.clear();
    selected_node_id_ = graph_.nodes.size() > 1
                            ? graph_.nodes[1].id
                            : (graph_.nodes.empty() ? "" : graph_.nodes[0].id);

    dtype_filter_items_.clear();
    dtype_filter_items_.push_back("ALL");
    for (const auto& [k, _] : model_.dtype_breakdown) {
        dtype_filter_items_.push_back(k);
    }
    selected_dtype_idx_ = 0;
    rebuild_tensor_filter();
    error_banner_.clear();
    status_banner_ = "Loaded " + model_.source_label + " (" +
                     std::to_string(model_.tensors.size()) + " tensors, header=" +
                     format_bytes(model_.header_bytes_parsed) + ")";
}

const graph::GraphNode* ModelVizUiApp::find_selected_node() const {
    if (selected_node_id_.empty()) return nullptr;
    for (const auto& n : graph_.nodes) {
        if (const auto* hit = find_node_recursive(n, selected_node_id_)) return hit;
    }
    for (const auto& sg : graph_.subgraphs) {
        if (const auto* hit = find_node_recursive(sg, selected_node_id_)) return hit;
    }
    return nullptr;
}

void ModelVizUiApp::render_top_toolbar() {
    const bool busy = loading_.load();
    ImGui::BeginDisabled(busy);

    if (callbacks_.pick_file_utf8 && ImGui::Button("Open File...")) {
        if (auto p = callbacks_.pick_file_utf8()) {
            open_local_async(*p);
        }
    }
    ImGui::SameLine();
    if (callbacks_.pick_folder_utf8 && ImGui::Button("Open Folder...")) {
        if (auto p = callbacks_.pick_folder_utf8()) {
            open_local_async(*p);
        }
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(340.0f);
    ImGui::InputTextWithHint(
        "##target", "Local .gguf/.safetensors path OR HF owner/repo[@rev]", path_input_, sizeof(path_input_)
    );
    ImGui::SameLine();
    ImGui::SetNextItemWidth(135.0f);
    ImGui::InputTextWithHint(
        "##token", "HF_TOKEN (opt)", hf_token_input_, sizeof(hf_token_input_), ImGuiInputTextFlags_Password
    );
    ImGui::SameLine();
    if (ImGui::Button("Inspect Local") && path_input_[0] != '\0') {
        open_local_async(path_input_);
    }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.03f, 0.57f, 0.70f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
    if (ImGui::Button("Inspect HF (Range)") && path_input_[0] != '\0') {
        open_hf_async(path_input_, hf_token_input_);
    }
    ImGui::PopStyleColor(2);

    // Row 2: Demo presets + Theme toggle + status/error message
    ImGui::TextDisabled("Demos:");
    ImGui::SameLine();
    if (ImGui::SmallButton("NemotronH Hybrid")) load_demo_preset(0);
    ImGui::SameLine();
    if (ImGui::SmallButton("Qwen3.5 Hybrid")) load_demo_preset(1);
    ImGui::SameLine();
    if (ImGui::SmallButton("Mamba-2 SSM")) load_demo_preset(2);
    ImGui::SameLine();
    if (ImGui::SmallButton("Flux.1 MMDiT")) load_demo_preset(3);

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    const char* theme_btn = (theme_ == UiTheme::Light) ? "Theme: Light" : "Theme: Dark";
    if (ImGui::SmallButton(theme_btn)) {
        theme_ = (theme_ == UiTheme::Light) ? UiTheme::Dark : UiTheme::Light;
        apply_theme(theme_);
    }

    ImGui::EndDisabled();

    if (!error_banner_.empty()) {
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.85f, 0.18f, 0.18f, 1.0f));
        ImGui::TextWrapped("Error: %s", error_banner_.c_str());
        ImGui::PopStyleColor();
    } else if (!status_banner_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled(" | %s", status_banner_.c_str());
    }
}

void ModelVizUiApp::render_summary_strip() {
    const bool is_light = (theme_ == UiTheme::Light);
    const ImVec4 text_col = is_light ? ImVec4(0.06f, 0.09f, 0.16f, 1.0f) : ImVec4(0.92f, 0.95f, 1.0f, 1.0f);
    const ImVec4 active_col = is_light ? ImVec4(0.02f, 0.55f, 0.35f, 1.0f) : ImVec4(0.15f, 0.88f, 0.58f, 1.0f);

    ImGui::BeginChild("SummaryStrip", ImVec2(0, 56.0f), ImGuiChildFlags_Borders);
    if (ImGui::BeginTable("SummaryCols", 6, ImGuiTableFlags_SizingStretchSame)) {
        auto cell = [&](const char* label, const std::string& val, ImVec4 col) {
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", label);
            ImGui::TextColored(col, "%s", val.c_str());
        };
        cell("MODEL", model_.model_name.empty() ? model_.source_label : model_.model_name, text_col);
        cell("ARCHITECTURE / RULE", graph_.matched_rule_id, text_col);
        cell("TOTAL PARAMS", format_params(graph_.total_parameters), text_col);
        cell("ACTIVE / TOKEN", format_params(graph_.active_parameters), active_col);
        cell("STATIC WEIGHTS", format_bytes(model_.total_weight_bytes), text_col);
        std::string io_str = format_bytes(model_.header_bytes_parsed);
        if (model_.network_requests > 0) {
            io_str += " (" + std::to_string(model_.network_requests) + " reqs)";
        } else {
            io_str += " (" + model_.io_backend + ")";
        }
        cell("HEADER READ", io_str, text_col);
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void ModelVizUiApp::render_graph_node_card(const graph::GraphNode& node, int depth) {
    ImGui::PushID(node.id.c_str());
    if (depth > 0) ImGui::Indent(18.0f);

    const bool is_light = (theme_ == UiTheme::Light);
    const bool selected = (selected_node_id_ == node.id);
    const ImVec4 accent = kind_color(node.kind);

    const ImVec4 card_bg = is_light
                               ? (selected ? ImVec4(0.90f, 0.94f, 1.00f, 1.0f) : ImVec4(0.985f, 0.990f, 1.00f, 1.0f))
                               : (selected ? ImVec4(0.13f, 0.19f, 0.34f, 1.0f) : ImVec4(0.085f, 0.118f, 0.215f, 1.0f));

    ImGui::PushStyleColor(ImGuiCol_ChildBg, card_bg);
    ImGui::PushStyleColor(
        ImGuiCol_Border,
        selected ? ImVec4(0.02f, 0.65f, 0.80f, 1.0f) : accent
    );

    ImGui::BeginChild(
        "NodeCard",
        ImVec2(0, 0),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY
    );

    // Header row
    ImGui::TextColored(accent, "[%s]", node.kind.c_str());
    ImGui::SameLine();
    if (ImGui::Selectable(node.label.c_str(), selected, ImGuiSelectableFlags_AllowOverlap, ImVec2(0, 0))) {
        selected_node_id_ = node.id;
    }
    if (node.repeat_count > 1) {
        ImGui::SameLine();
        const ImVec4 rep_col = is_light ? ImVec4(0.28f, 0.30f, 0.78f, 1.0f) : ImVec4(0.75f, 0.80f, 1.0f, 1.0f);
        ImGui::TextColored(rep_col, "(x %llu)", static_cast<unsigned long long>(node.repeat_count));
    }

    if (!node.children.empty()) {
        ImGui::SameLine();
        bool& exp = expanded_nodes_[node.id];
        if (ImGui::SmallButton(exp ? "Collapse [-]" : "Expand [+]")) {
            exp = !exp;
        }
    }

    // Metrics line
    ImGui::TextDisabled(
        "Params: %s  |  Active: %s  |  Size: %s",
        format_params(node.total_parameters).c_str(),
        format_params(node.active_parameters).c_str(),
        format_bytes(node.byte_size).c_str()
    );
    const ImVec4 attr_col = is_light ? ImVec4(0.20f, 0.35f, 0.60f, 1.0f) : ImVec4(0.70f, 0.82f, 0.95f, 1.0f);
    for (const auto& [k, v] : node.attributes) {
        ImGui::SameLine();
        ImGui::TextColored(attr_col, " [%s: %s]", k.c_str(), v.c_str());
    }

    // Expanded internal branches, sub-nodes, and skip connections
    if (!node.children.empty() && expanded_nodes_[node.id]) {
        ImGui::Separator();
        for (const auto& child : node.children) {
            render_graph_node_card(child, depth + 1);
        }
        if (!node.internal_edges.empty()) {
            ImGui::Spacing();
            ImGui::TextDisabled("Internal Dataflow & Residual Skip Connections:");
            for (const auto& e : node.internal_edges) {
                const ImVec4 ecol = e.is_residual
                                        ? (is_light ? ImVec4(0.78f, 0.45f, 0.02f, 1.0f) : ImVec4(0.98f, 0.78f, 0.25f, 1.0f))
                                        : (is_light ? ImVec4(0.22f, 0.32f, 0.48f, 1.0f) : ImVec4(0.68f, 0.78f, 0.92f, 1.0f));
                ImGui::TextColored(
                    ecol,
                    "  %s -> %s  (%s)%s",
                    e.from.c_str(),
                    e.to.c_str(),
                    e.label.c_str(),
                    e.is_residual ? " [RESIDUAL]" : ""
                );
            }
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    if (depth > 0) ImGui::Unindent(18.0f);
    ImGui::PopID();
}

void ModelVizUiApp::render_inspector_drawer() {
    const bool is_light = (theme_ == UiTheme::Light);
    const graph::GraphNode* node = find_selected_node();
    ImGui::BeginChild("InspectorDrawer", ImVec2(0, 0), ImGuiChildFlags_Borders);
    ImGui::TextColored(col_accent(is_light), "INSPECTOR");
    ImGui::Separator();

    if (node == nullptr) {
        ImGui::TextWrapped("Click any node, layer group, or expanded sub-node in the graph to inspect its tensors, shapes, dtypes, and mathematical role.");
        ImGui::EndChild();
        return;
    }

    ImGui::TextWrapped("%s", node->label.c_str());
    ImGui::TextDisabled("op: %s | kind: %s", node->op.c_str(), node->kind.c_str());
    ImGui::Spacing();
    ImGui::TextWrapped("%s", node->role.c_str());
    ImGui::Separator();

    ImGui::Text("Total Parameters : %s", format_params(node->total_parameters).c_str());
    ImGui::TextColored(
        col_active(is_light),
        "Active / Token   : %s",
        format_params(node->active_parameters).c_str()
    );
    ImGui::Text("Static Weight    : %s", format_bytes(node->byte_size).c_str());
    if (node->layer_start >= 0) {
        ImGui::Text("Layer Range      : L%lld .. L%lld (x%llu)",
                    static_cast<long long>(node->layer_start),
                    static_cast<long long>(node->layer_end),
                    static_cast<unsigned long long>(node->repeat_count));
    }

    if (!node->attributes.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("ATTRIBUTES");
        for (const auto& [k, v] : node->attributes) {
            ImGui::BulletText("%s: %s", k.c_str(), v.c_str());
        }
    }

    if (!node->tensors.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("ATTACHED TENSORS (%zu)", node->tensors.size());
        if (ImGui::BeginTable("InspTensors", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY)) {
            ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Dtype", ImGuiTableColumnFlags_WidthFixed, 58.0f);
            ImGui::TableSetupColumn("Shape", ImGuiTableColumnFlags_WidthFixed, 95.0f);
            ImGui::TableHeadersRow();
            const size_t limit = std::min<size_t>(node->tensors.size(), 256);
            for (size_t i = 0; i < limit; ++i) {
                const auto& t = node->tensors[i];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(t.name.c_str());
                ImGui::TableNextColumn();
                ImGui::TextColored(col_dtype(is_light), "%s", t.dtype.c_str());
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(format_shape(t.dims).c_str());
            }
            ImGui::EndTable();
        }
    }

    ImGui::EndChild();
}

void ModelVizUiApp::render_graph_tab() {
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float inspector_w = std::clamp(avail_w * 0.30f, 310.0f, 440.0f);

    ImGui::BeginChild("GraphPane", ImVec2(avail_w - inspector_w - 8.0f, 0), ImGuiChildFlags_Borders);
    ImGui::Text("%s", graph_.matched_rule_name.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%s)", graph_.is_fallback ? "Prefix-Tree Fallback" : graph_.architecture_family.c_str());
    ImGui::Separator();

    if (!graph_.subgraphs.empty()) {
        ImGui::TextDisabled("AUXILIARY / MULTIMODAL SUBGRAPHS");
        for (const auto& sg : graph_.subgraphs) {
            render_graph_node_card(sg, 0);
        }
        ImGui::Spacing();
        ImGui::Separator();
    }

    for (size_t i = 0; i < graph_.nodes.size(); ++i) {
        render_graph_node_card(graph_.nodes[i], 0);
        if (i + 1 < graph_.nodes.size()) {
            const std::string& elbl = (i < graph_.edges.size() && !graph_.edges[i].label.empty())
                                          ? graph_.edges[i].label
                                          : std::string("hidden_states");
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 24.0f);
            ImGui::TextDisabled("  |  v  %s", elbl.c_str());
        }
    }
    ImGui::EndChild();

    ImGui::SameLine();
    render_inspector_drawer();
}

void ModelVizUiApp::render_memory_tab() {
    static const char* kKvDtypes[] = {"F16", "BF16", "FP8", "Q8_0", "Q4_0", "F32"};
    static const char* kStateDtypes[] = {"F32", "BF16", "F16"};

    const uint64_t ctx_len = static_cast<uint64_t>(std::llround(std::pow(2.0, static_cast<double>(ctx_log2_))));

    graph::MemoryEstimateRequest req;
    req.context_length = ctx_len;
    req.batch_size = static_cast<uint64_t>(std::max(1, batch_size_));
    req.kv_cache_dtype = kKvDtypes[kv_dtype_idx_];
    req.state_dtype = kStateDtypes[state_dtype_idx_];

    const auto est = graph::estimate_runtime_memory(model_, graph_.hyperparams, req);

    ImGui::BeginChild("MemoryControls", ImVec2(0, 115.0f), ImGuiChildFlags_Borders);
    ImGui::Text("Context Length: %llu tokens (1K .. 1M logarithmic slider)", static_cast<unsigned long long>(ctx_len));
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##ctx_slider", &ctx_log2_, 10.0f, 20.0f, "2^%.2f");

    ImGui::SetNextItemWidth(120.0f);
    ImGui::InputInt("Batch Size", &batch_size_);
    if (batch_size_ < 1) batch_size_ = 1;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120.0f);
    ImGui::Combo("KV-Cache Dtype", &kv_dtype_idx_, kKvDtypes, IM_ARRAYSIZE(kKvDtypes));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120.0f);
    ImGui::Combo("SSM/Conv State Dtype", &state_dtype_idx_, kStateDtypes, IM_ARRAYSIZE(kStateDtypes));
    ImGui::EndChild();

    ImGui::Spacing();

    // GPU-rendered Stacked VRAM Breakdown Bar
    const double total_d = std::max(1.0, static_cast<double>(est.total_vram_bytes));
    const float w_frac = static_cast<float>(static_cast<double>(est.static_weight_bytes) / total_d);
    const float kv_frac = static_cast<float>(static_cast<double>(est.kv_cache_bytes) / total_d);
    const float rec_frac = static_cast<float>(static_cast<double>(est.recurrent_state_bytes) / total_d);

    ImGui::Text("Total Estimated VRAM: %s", format_bytes(est.total_vram_bytes).c_str());
    const ImVec2 bar_pos = ImGui::GetCursorScreenPos();
    const float bar_w = ImGui::GetContentRegionAvail().x;
    const float bar_h = 28.0f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(bar_pos, ImVec2(bar_pos.x + bar_w, bar_pos.y + bar_h), IM_COL32(20, 28, 52, 255), 6.0f);

    float x = bar_pos.x;
    if (w_frac > 0.0f) {
        const float seg = bar_w * w_frac;
        dl->AddRectFilled(ImVec2(x, bar_pos.y), ImVec2(x + seg, bar_pos.y + bar_h), IM_COL32(99, 102, 241, 255), 4.0f);
        x += seg;
    }
    if (kv_frac > 0.0f) {
        const float seg = bar_w * kv_frac;
        dl->AddRectFilled(ImVec2(x, bar_pos.y), ImVec2(x + seg, bar_pos.y + bar_h), IM_COL32(245, 158, 11, 255), 4.0f);
        x += seg;
    }
    if (rec_frac > 0.0f) {
        const float seg = bar_w * rec_frac;
        dl->AddRectFilled(ImVec2(x, bar_pos.y), ImVec2(x + seg, bar_pos.y + bar_h), IM_COL32(16, 185, 129, 255), 4.0f);
    }
    ImGui::Dummy(ImVec2(bar_w, bar_h + 10.0f));

    if (ImGui::BeginTable("MemCards", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.45f, 0.50f, 1.0f, 1.0f), "STATIC WEIGHTS");
        ImGui::Text("%s (%.1f%%)", format_bytes(est.static_weight_bytes).c_str(), w_frac * 100.0f);
        ImGui::TextDisabled("Exact sum from tensor shapes & quant bit-widths");

        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.96f, 0.65f, 0.12f, 1.0f), "DYNAMIC KV-CACHE%s",
                           est.uses_mla_kv_compression ? " (MLA)" : "");
        ImGui::Text("%s (%.1f%%)", format_bytes(est.kv_cache_bytes).c_str(), kv_frac * 100.0f);
        ImGui::TextDisabled("%s/token across %llu attention layer(s)",
                            format_bytes(est.kv_bytes_per_token).c_str(),
                            static_cast<unsigned long long>(est.attention_layers_counted));

        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.10f, 0.85f, 0.55f, 1.0f), "CONSTANT RECURRENT STATE");
        ImGui::Text("%s (%.1f%%)", format_bytes(est.recurrent_state_bytes).c_str(), rec_frac * 100.0f);
        ImGui::TextDisabled("SSM: %s | Conv: %s | DeltaNet: %s",
                            format_bytes(est.ssm_state_bytes).c_str(),
                            format_bytes(est.conv_state_bytes).c_str(),
                            format_bytes(est.deltanet_state_bytes).c_str());
        ImGui::EndTable();
    }
}

void ModelVizUiApp::render_treemap_tab() {
    // Walk breadcrumb stack safely
    const graph::TreemapNode* cur = &graph_.treemap_root;
    std::vector<const graph::TreemapNode*> crumbs = {cur};
    for (size_t idx : treemap_path_) {
        if (idx < cur->children.size()) {
            cur = &cur->children[idx];
            crumbs.push_back(cur);
        } else {
            treemap_path_.clear();
            break;
        }
    }

    for (size_t i = 0; i < crumbs.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine();
            ImGui::TextDisabled("/");
            ImGui::SameLine();
        }
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::SmallButton(crumbs[i]->name.empty() ? "root" : crumbs[i]->name.c_str())) {
            treemap_path_.resize(i);
        }
        ImGui::PopID();
    }

    ImGui::Separator();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    static const ImU32 kPalette[] = {
        IM_COL32(79, 70, 229, 235),
        IM_COL32(8, 145, 178, 235),
        IM_COL32(5, 150, 105, 235),
        IM_COL32(217, 119, 6, 235),
        IM_COL32(219, 39, 119, 235),
        IM_COL32(124, 58, 237, 235),
        IM_COL32(37, 99, 235, 235),
        IM_COL32(13, 148, 136, 235),
    };

    const auto& items = cur->children;
    if (items.empty()) {
        ImGui::Text("Leaf module: %s (%s, %s params)",
                    cur->full_prefix.c_str(),
                    format_bytes(cur->byte_size).c_str(),
                    format_params(cur->total_parameters).c_str());
        return;
    }

    double remaining_bytes = 0.0;
    for (const auto& c : items) remaining_bytes += static_cast<double>(std::max<uint64_t>(1, c.byte_size));

    float rx = origin.x;
    float ry = origin.y;
    float rw = std::max(100.0f, avail.x);
    float rh = std::max(120.0f, avail.y - 4.0f);

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool clicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    std::optional<size_t> drill_target;

    for (size_t i = 0; i < items.size(); ++i) {
        const auto& c = items[i];
        const double val = static_cast<double>(std::max<uint64_t>(1, c.byte_size));
        const float frac = static_cast<float>(val / std::max(1.0, remaining_bytes));
        remaining_bytes -= val;

        ImVec2 p0(rx, ry), p1;
        if (rw >= rh) {
            const float w = std::max(4.0f, rw * frac);
            p1 = ImVec2(rx + w, ry + rh);
            rx += w;
            rw = std::max(0.0f, rw - w);
        } else {
            const float h = std::max(4.0f, rh * frac);
            p1 = ImVec2(rx + rw, ry + h);
            ry += h;
            rh = std::max(0.0f, rh - h);
        }

        const ImVec2 pad0(p0.x + 2.0f, p0.y + 2.0f);
        const ImVec2 pad1(p1.x - 2.0f, p1.y - 2.0f);
        const bool hovered = mouse.x >= pad0.x && mouse.x <= pad1.x &&
                             mouse.y >= pad0.y && mouse.y <= pad1.y;

        dl->AddRectFilled(pad0, pad1, kPalette[i % IM_ARRAYSIZE(kPalette)], 5.0f);
        if (hovered) {
            dl->AddRect(pad0, pad1, IM_COL32(255, 255, 255, 230), 5.0f, 0, 2.0f);
            ImGui::BeginTooltip();
            ImGui::Text("%s", c.full_prefix.c_str());
            ImGui::Text("Size: %s | Params: %s | Tensors: %llu",
                        format_bytes(c.byte_size).c_str(),
                        format_params(c.total_parameters).c_str(),
                        static_cast<unsigned long long>(c.tensor_count));
            if (!c.children.empty()) ImGui::TextDisabled("Click to drill down");
            ImGui::EndTooltip();
            if (clicked && !c.children.empty()) {
                drill_target = i;
            }
        }

        if ((pad1.x - pad0.x) > 75.0f && (pad1.y - pad0.y) > 36.0f) {
            dl->PushClipRect(pad0, pad1, true);
            dl->AddText(ImVec2(pad0.x + 8.0f, pad0.y + 6.0f), IM_COL32(255, 255, 255, 255), c.name.c_str());
            const std::string sub = format_bytes(c.byte_size) + " (" + format_params(c.total_parameters) + ")";
            dl->AddText(ImVec2(pad0.x + 8.0f, pad0.y + 24.0f), IM_COL32(235, 245, 255, 220), sub.c_str());
            dl->PopClipRect();
        }
    }

    ImGui::Dummy(avail);
    if (drill_target.has_value()) {
        treemap_path_.push_back(*drill_target);
    }
}

void ModelVizUiApp::render_explorer_tab() {
    const bool is_light = (theme_ == UiTheme::Light);
    if (ImGui::BeginTabBar("ExplorerSubTabs")) {
        if (ImGui::BeginTabItem("Searchable Tensor Table")) {
            ImGui::SetNextItemWidth(340.0f);
            if (ImGui::InputTextWithHint("##tsearch", "Filter tensors (q_proj, A_log, experts, conv1d)...", tensor_search_, sizeof(tensor_search_))) {
                rebuild_tensor_filter();
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(140.0f);
            if (ImGui::BeginCombo("Dtype", dtype_filter_items_.empty() ? "ALL" : dtype_filter_items_[selected_dtype_idx_].c_str())) {
                for (size_t i = 0; i < dtype_filter_items_.size(); ++i) {
                    const bool is_sel = (static_cast<int>(i) == selected_dtype_idx_);
                    if (ImGui::Selectable(dtype_filter_items_[i].c_str(), is_sel)) {
                        selected_dtype_idx_ = static_cast<int>(i);
                        rebuild_tensor_filter();
                    }
                }
                ImGui::EndCombo();
            }

            ImGui::SameLine();
            ImGui::TextDisabled("(%zu of %zu tensors)", filtered_tensor_indices_.size(), model_.tensors.size());

            if (ImGui::BeginTable("TensorTable", 6, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable)) {
                ImGui::TableSetupScrollFreeze(0, 1);
                ImGui::TableSetupColumn("Tensor Name", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("Dtype", ImGuiTableColumnFlags_WidthFixed, 75.0f);
                ImGui::TableSetupColumn("Shape", ImGuiTableColumnFlags_WidthFixed, 145.0f);
                ImGui::TableSetupColumn("Parameters", ImGuiTableColumnFlags_WidthFixed, 95.0f);
                ImGui::TableSetupColumn("Byte Size", ImGuiTableColumnFlags_WidthFixed, 95.0f);
                ImGui::TableSetupColumn("BPW", ImGuiTableColumnFlags_WidthFixed, 60.0f);
                ImGui::TableHeadersRow();

                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(filtered_tensor_indices_.size()));
                while (clipper.Step()) {
                    for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                        const auto& t = model_.tensors[filtered_tensor_indices_[static_cast<size_t>(row)]];
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(t.name.c_str());
                        ImGui::TableNextColumn();
                        ImGui::TextColored(col_dtype(is_light), "%s", t.dtype.c_str());
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(format_shape(t.dims).c_str());
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(format_params(t.element_count).c_str());
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(format_bytes(t.byte_size).c_str());
                        ImGui::TableNextColumn();
                        ImGui::Text("%.2f", t.bits_per_weight);
                    }
                }
                ImGui::EndTable();
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Raw Metadata & config.json")) {
            const float half_w = (ImGui::GetContentRegionAvail().x - 8.0f) * 0.5f;
            ImGui::BeginChild("MetaKV", ImVec2(half_w, 0), ImGuiChildFlags_Borders);
            ImGui::Text("GGUF / SafeTensors Metadata (%zu entries)", model_.metadata.size());
            ImGui::Separator();
            if (ImGui::BeginTable("MetaTable", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY)) {
                ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableHeadersRow();
                for (const auto& entry : model_.metadata) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(entry.key.c_str());
                    ImGui::TableNextColumn();
                    const std::string vs = metadata_value_to_string(entry.value);
                    ImGui::TextWrapped("%s", vs.c_str());
                }
                ImGui::EndTable();
            }
            ImGui::EndChild();

            ImGui::SameLine();
            ImGui::BeginChild("CfgJson", ImVec2(0, 0), ImGuiChildFlags_Borders);
            ImGui::Text("Sanitized config.json%s",
                        model_.config_had_nonstandard_json ? " [Infinity/NaN sanitized]" : "");
            ImGui::Separator();
            if (model_.has_config_json) {
                constexpr size_t kMaxPreviewBytes = 65536;
                if (model_.sanitized_config_json.size() <= kMaxPreviewBytes) {
                    ImGui::TextWrapped("%s", model_.sanitized_config_json.c_str());
                } else {
                    const std::string preview =
                        model_.sanitized_config_json.substr(0, kMaxPreviewBytes);
                    ImGui::TextWrapped("%s", preview.c_str());
                    ImGui::Separator();
                    ImGui::TextDisabled(
                        "... truncated display at 64 KiB (full config.json is %s)",
                        format_bytes(model_.sanitized_config_json.size()).c_str()
                    );
                }
            } else {
                ImGui::TextDisabled("No config.json attached.");
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

void ModelVizUiApp::render_frame() {
    poll_async_result();

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);

    constexpr ImGuiWindowFlags kRootFlags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::Begin("ModelVizRoot", nullptr, kRootFlags);
    render_top_toolbar();
    render_summary_strip();

    if (ImGui::BeginTabBar("MainTabs")) {
        if (ImGui::BeginTabItem("Architecture Graph")) {
            render_graph_tab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Memory & State Calculator")) {
            render_memory_tab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Parameter Treemap")) {
            render_treemap_tab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Tensors & Metadata")) {
            render_explorer_tab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

} // namespace mv::gui
