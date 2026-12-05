// SPDX-License-Identifier: AGPL-3.0-or-later

#include "graph/rule_engine.hpp"
#include "common/endian.hpp"
#include "json/json_sanitized.hpp"
#include "platform/file_source.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

namespace mv::graph {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > haystack.size()) return false;
    const auto it = std::search(
        haystack.begin(),
        haystack.end(),
        needle.begin(),
        needle.end(),
        [](unsigned char a, unsigned char b) noexcept {
            return std::tolower(a) == std::tolower(b);
        }
    );
    return it != haystack.end();
}

// Token-aware architecture identifier match: short patterns (<= 3 chars like "dit", "wan", "phi")
// must match on non-alphanumeric token boundaries so "dit" never matches "Edit" or "Edition".
bool arch_pattern_matches(std::string_view arch, std::string_view pat) noexcept {
    if (arch.empty() || pat.empty()) return false;
    if (pat.size() > 3) {
        return contains_ci(arch, pat);
    }
    if (pat.size() > arch.size()) return false;
    size_t pos = 0;
    while (pos + pat.size() <= arch.size()) {
        const auto sub = arch.substr(pos);
        const auto it = std::search(
            sub.begin(),
            sub.end(),
            pat.begin(),
            pat.end(),
            [](unsigned char a, unsigned char b) noexcept {
                return std::tolower(a) == std::tolower(b);
            }
        );
        if (it == sub.end()) return false;
        const size_t hit = pos + static_cast<size_t>(it - sub.begin());
        const bool left_ok =
            (hit == 0) || !std::isalnum(static_cast<unsigned char>(arch[hit - 1]));
        const size_t after = hit + pat.size();
        const bool right_ok =
            (after == arch.size()) || !std::isalnum(static_cast<unsigned char>(arch[after]));
        if (left_ok && right_ok) return true;
        pos = hit + 1;
    }
    return false;
}

bool starts_with_ci(std::string_view str, std::string_view prefix) noexcept {
    if (prefix.empty() || prefix.size() > str.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(str[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool starts_with_any_ci(std::string_view name, const std::vector<std::string>& prefixes) noexcept {
    for (const auto& p : prefixes) {
        if (starts_with_ci(name, p)) {
            return true;
        }
    }
    return false;
}

// Extract numeric layer index from tensor names like:
//   "model.layers.12.self_attn.q_proj.weight" -> 12
//   "backbone.layers.3.mixer.in_proj.weight"  -> 3
//   "blk.7.attn_q.weight"                     -> 7
//   "transformer.h.2.attn.c_attn.weight"      -> 2
std::optional<uint64_t> extract_layer_index(std::string_view name) noexcept {
    constexpr std::string_view kMarkers[] = {
        ".layers.", "layers.", ".blk.", "blk.", ".blocks.", "blocks.", ".h.", "h."
    };
    for (std::string_view m : kMarkers) {
        size_t pos = name.find(m);
        if (pos == std::string_view::npos) continue;
        // Avoid matching "layers." inside a longer word if m doesn't start with '.'
        if (m.front() != '.' && pos > 0 && name[pos - 1] != '.' && name[pos - 1] != '/') {
            continue;
        }
        const size_t num_start = pos + m.size();
        size_t num_end = num_start;
        while (num_end < name.size() && std::isdigit(static_cast<unsigned char>(name[num_end]))) {
            ++num_end;
        }
        if (num_end > num_start && (num_end == name.size() || name[num_end] == '.')) {
            uint64_t idx = 0;
            const auto [ptr, ec] = std::from_chars(
                name.data() + num_start, name.data() + num_end, idx
            );
            if (ec == std::errc{} && ptr == name.data() + num_end) {
                return idx;
            }
        }
    }
    return std::nullopt;
}

bool is_embedding_tensor(std::string_view name) {
    const std::string l = to_lower_ascii(name);
    return l.find("embed_tokens") != std::string::npos ||
           l.find("token_embd") != std::string::npos ||
           l.find("wte.") != std::string::npos ||
           l.find("word_embeddings") != std::string::npos ||
           l.find("backbone.embeddings") != std::string::npos;
}

bool is_lm_head_tensor(std::string_view name) {
    const std::string l = to_lower_ascii(name);
    return l.find("lm_head") != std::string::npos ||
           l == "output.weight" || l == "output.bias";
}

bool is_final_norm_tensor(std::string_view name) {
    if (extract_layer_index(name).has_value()) return false;
    const std::string l = to_lower_ascii(name);
    return l == "model.norm.weight" || l == "backbone.norm_f.weight" ||
           l == "norm_f.weight" || l == "output_norm.weight" ||
           l == "transformer.ln_f.weight" || l.ends_with(".final_layernorm.weight") ||
           l.ends_with(".norm_f.weight");
}

bool is_mtp_tensor(std::string_view name) {
    const std::string l = to_lower_ascii(name);
    return l.starts_with("mtp.") || l.find(".mtp.") != std::string::npos;
}

bool is_routed_expert_tensor(std::string_view name) {
    const std::string l = to_lower_ascii(name);
    if (l.find("shared_expert") != std::string::npos || l.find("shexp") != std::string::npos) {
        return false;
    }
    return l.find(".experts.") != std::string::npos ||
           l.find("ffn_gate_exps") != std::string::npos ||
           l.find("ffn_up_exps") != std::string::npos ||
           l.find("ffn_down_exps") != std::string::npos ||
           l.find("experts.w1") != std::string::npos ||
           l.find("experts.w2") != std::string::npos ||
           l.find("experts.w3") != std::string::npos;
}

// Helper to lookup uint64 / string / double from config.json (root or text_config)
struct ConfigReader {
    json::JsonDoc doc;
    yyjson_val* root = nullptr;
    yyjson_val* text_cfg = nullptr;

    explicit ConfigReader(const ModelIR& model) {
        if (model.has_config_json && !model.sanitized_config_json.empty()) {
            auto r = json::parse_strict_json(model.sanitized_config_json);
            if (r) {
                doc = std::move(r).value();
                root = doc.root();
                if (root != nullptr && yyjson_is_obj(root)) {
                    yyjson_val* tc = yyjson_obj_get(root, "text_config");
                    if (tc != nullptr && yyjson_is_obj(tc)) {
                        text_cfg = tc;
                    }
                }
            }
        }
    }

    yyjson_val* get(const char* key) const noexcept {
        if (root != nullptr && yyjson_is_obj(root)) {
            if (yyjson_val* v = yyjson_obj_get(root, key); v != nullptr) {
                return v;
            }
        }
        if (text_cfg != nullptr) {
            if (yyjson_val* v = yyjson_obj_get(text_cfg, key); v != nullptr) {
                return v;
            }
        }
        return nullptr;
    }

    bool has_key(std::string_view key) const noexcept {
        const std::string k(key);
        return get(k.c_str()) != nullptr;
    }

    std::optional<uint64_t> u64(const char* key) const noexcept {
        return json::get_u64(get(key));
    }

    std::optional<double> f64(const char* key) const noexcept {
        return json::get_number_or_inf_nan(get(key));
    }

    std::optional<std::string_view> str(const char* key) const noexcept {
        return json::get_str(get(key));
    }
};

// Helper to lookup GGUF metadata KV by suffix (e.g. ".block_count" matches "llama.block_count")
std::optional<uint64_t> gguf_meta_u64(const ModelIR& model, std::string_view suffix) {
    for (const auto& entry : model.metadata) {
        if (entry.key == suffix || entry.key.ends_with(suffix)) {
            if (std::holds_alternative<uint64_t>(entry.value)) {
                return std::get<uint64_t>(entry.value);
            }
            if (std::holds_alternative<int64_t>(entry.value)) {
                const int64_t v = std::get<int64_t>(entry.value);
                if (v >= 0) return static_cast<uint64_t>(v);
            }
        }
    }
    return std::nullopt;
}

std::optional<double> gguf_meta_f64(const ModelIR& model, std::string_view suffix) {
    for (const auto& entry : model.metadata) {
        if (entry.key == suffix || entry.key.ends_with(suffix)) {
            if (std::holds_alternative<double>(entry.value)) {
                return std::get<double>(entry.value);
            }
            if (std::holds_alternative<uint64_t>(entry.value)) {
                return static_cast<double>(std::get<uint64_t>(entry.value));
            }
        }
    }
    return std::nullopt;
}

std::optional<std::string_view> gguf_meta_str(const ModelIR& model, std::string_view suffix) {
    for (const auto& entry : model.metadata) {
        if (entry.key == suffix || entry.key.ends_with(suffix)) {
            if (std::holds_alternative<std::string>(entry.value)) {
                return std::get<std::string>(entry.value);
            }
        }
    }
    return std::nullopt;
}

void read_str_array(yyjson_val* arr, std::vector<std::string>& out) {
    if (arr == nullptr || !yyjson_is_arr(arr)) return;
    size_t i = 0;
    size_t n = 0;
    yyjson_val* v = nullptr;
    yyjson_arr_foreach(arr, i, n, v) {
        if (auto sv = json::get_str(v)) {
            out.emplace_back(*sv);
        }
    }
}

bool rule_matches(
    const ArchitectureRule& rule,
    const ModelIR& model,
    const ConfigReader& cfg,
    const std::vector<uint64_t>& tensor_indices
) {
    bool arch_hit = false;
    if (!model.architecture.empty()) {
        for (const auto& pat : rule.arch_patterns) {
            if (arch_pattern_matches(model.architecture, pat)) {
                arch_hit = true;
                break;
            }
        }
    }

    bool cfg_hit = false;
    for (const auto& key : rule.config_any_keys) {
        if (cfg.has_key(key) || gguf_meta_str(model, "." + key).has_value() ||
            gguf_meta_u64(model, "." + key).has_value()) {
            cfg_hit = true;
            break;
        }
    }

    bool tensor_any_hit = false;
    if (!rule.tensor_any_substrings.empty()) {
        for (uint64_t ti : tensor_indices) {
            const auto& tname = model.tensors[static_cast<size_t>(ti)].name;
            for (const auto& sub : rule.tensor_any_substrings) {
                if (contains_ci(tname, sub)) {
                    tensor_any_hit = true;
                    break;
                }
            }
            if (tensor_any_hit) break;
        }
    }

    bool tensor_all_hit = !rule.tensor_all_substrings.empty();
    if (tensor_all_hit) {
        for (const auto& sub : rule.tensor_all_substrings) {
            bool found = false;
            for (uint64_t ti : tensor_indices) {
                if (contains_ci(model.tensors[static_cast<size_t>(ti)].name, sub)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                tensor_all_hit = false;
                break;
            }
        }
    }

    return arch_hit || cfg_hit || tensor_any_hit || tensor_all_hit;
}

GraphTensorRef make_tensor_ref(const ModelIR& model, uint64_t idx) {
    const auto& t = model.tensors[static_cast<size_t>(idx)];
    return GraphTensorRef{idx, t.name, t.dtype, t.dims, t.element_count, t.byte_size};
}

uint64_t compute_active_params_for_tensor(
    const TensorInfo& t,
    const ArchHyperParams& hp
) noexcept {
    if (hp.is_moe && hp.num_routed_experts > 0 && hp.num_active_experts > 0 &&
        hp.num_active_experts < hp.num_routed_experts &&
        is_routed_expert_tensor(t.name)) {
        // Active fraction = k / E
        const double ratio = static_cast<double>(hp.num_active_experts) /
                             static_cast<double>(hp.num_routed_experts);
        return static_cast<uint64_t>(static_cast<double>(t.element_count) * ratio);
    }
    return t.element_count;
}

GraphNode build_layer_group_node(
    const BlockTemplateRule& tpl,
    const std::string& group_id,
    uint64_t repeat_count,
    int64_t layer_start,
    int64_t layer_end,
    const ModelIR& model,
    const std::vector<uint64_t>& group_tensor_indices,
    const ArchHyperParams& hp
) {
    GraphNode group;
    group.id = group_id;
    group.label = repeat_count > 1
                      ? (std::to_string(repeat_count) + "x " + tpl.label)
                      : tpl.label;
    group.op = "layer_group";
    group.kind = tpl.kind;
    group.role = "Collapsible block group (layers " + std::to_string(layer_start) + ".." +
                 std::to_string(layer_end) + ")";
    group.repeat_count = repeat_count;
    group.layer_start = layer_start;
    group.layer_end = layer_end;
    group.internal_edges = tpl.edges;

    // Annotate architectural attributes
    if (tpl.kind == "attention" || tpl.kind == "transformer" || tpl.kind == "moe_transformer") {
        if (hp.is_mla) {
            group.attributes.emplace_back("attention_type", "MLA (Multi-Head Latent Attention)");
            group.attributes.emplace_back("kv_lora_rank", std::to_string(hp.kv_lora_rank));
        } else if (hp.num_attention_heads > 0 && hp.num_kv_heads > 0) {
            const std::string attn_type =
                (hp.num_kv_heads == hp.num_attention_heads) ? "MHA" : "GQA";
            group.attributes.emplace_back("attention_type", attn_type);
            group.attributes.emplace_back(
                "heads",
                std::to_string(hp.num_attention_heads) + " Q / " +
                    std::to_string(hp.num_kv_heads) + " KV"
            );
        }
        if (hp.sliding_window > 0) {
            group.attributes.emplace_back("sliding_window", std::to_string(hp.sliding_window));
        }
    }
    if (tpl.kind == "moe" || tpl.kind == "moe_transformer") {
        if (hp.num_routed_experts > 0) {
            group.attributes.emplace_back(
                "experts",
                "top-" + std::to_string(hp.num_active_experts) + " of " +
                    std::to_string(hp.num_routed_experts)
            );
        }
        if (hp.num_shared_experts > 0) {
            group.attributes.emplace_back("shared_experts", std::to_string(hp.num_shared_experts));
        }
        if (hp.has_aux_free_bias) {
            group.attributes.emplace_back("load_balance", "aux-loss-free (e_score_correction_bias)");
        }
    }
    if (tpl.kind == "mamba2") {
        if (hp.ssm_state_size > 0) {
            group.attributes.emplace_back("ssm_state_size", std::to_string(hp.ssm_state_size));
        }
        if (hp.ssm_conv_kernel > 0) {
            group.attributes.emplace_back("conv_kernel", std::to_string(hp.ssm_conv_kernel));
        }
    }

    // Create internal sub-nodes from template
    group.children.reserve(tpl.subnodes.size());
    for (const auto& sn : tpl.subnodes) {
        GraphNode child;
        child.id = group_id + "." + sn.id;
        child.label = sn.label;
        child.op = sn.op;
        child.kind = tpl.kind;
        child.role = sn.role;
        child.layer_start = layer_start;
        child.layer_end = layer_end;
        group.children.push_back(std::move(child));
    }

    // Assign each tensor in this layer group to its matching sub-node
    for (uint64_t tidx : group_tensor_indices) {
        const auto& t = model.tensors[static_cast<size_t>(tidx)];
        const uint64_t active_p = compute_active_params_for_tensor(t, hp);
        group.total_parameters += t.element_count;
        group.active_parameters += active_p;
        group.byte_size += t.byte_size;

        // Assign to the sub-node with the longest (most specific) matching tensor pattern so
        // specific names like "mixer.norm.weight" are never shadowed by generic "norm".
        size_t best_si = tpl.subnodes.size();
        size_t best_pat_len = 0;
        for (size_t si = 0; si < tpl.subnodes.size(); ++si) {
            for (const auto& pat : tpl.subnodes[si].tensor_match) {
                if (pat.size() > best_pat_len && contains_ci(t.name, pat)) {
                    best_pat_len = pat.size();
                    best_si = si;
                }
            }
        }
        if (best_si < tpl.subnodes.size()) {
            auto& cn = group.children[best_si];
            cn.tensors.push_back(make_tensor_ref(model, tidx));
            cn.total_parameters += t.element_count;
            cn.active_parameters += active_p;
            cn.byte_size += t.byte_size;
        } else {
            group.tensors.push_back(make_tensor_ref(model, tidx));
        }
    }

    return group;
}

struct MutableTree {
    std::string name;
    std::string full_prefix;
    uint64_t tensor_count = 0;
    uint64_t total_parameters = 0;
    uint64_t byte_size = 0;
    std::unordered_map<std::string, MutableTree> children;
};

TreemapNode freeze_treemap(const MutableTree& node) {
    TreemapNode out;
    out.name = node.name;
    out.full_prefix = node.full_prefix;
    out.tensor_count = node.tensor_count;
    out.total_parameters = node.total_parameters;
    out.byte_size = node.byte_size;
    out.children.reserve(node.children.size());
    for (const auto& [k, child] : node.children) {
        out.children.push_back(freeze_treemap(child));
    }
    // Sort children by byte_size descending for treemap visualization
    std::sort(
        out.children.begin(),
        out.children.end(),
        [](const TreemapNode& a, const TreemapNode& b) {
            if (a.byte_size != b.byte_size) return a.byte_size > b.byte_size;
            return a.name < b.name;
        }
    );
    return out;
}

GraphNode build_subgraph_cluster(
    std::string id,
    std::string label,
    std::string kind,
    std::string role,
    const ModelIR& model,
    const std::vector<uint64_t>& indices,
    const ArchHyperParams& hp
) {
    GraphNode node;
    node.id = std::move(id);
    node.label = std::move(label);
    node.op = "subgraph";
    node.kind = std::move(kind);
    node.role = std::move(role);

    uint64_t max_sub_layer = 0;
    bool has_sub_layers = false;
    for (uint64_t idx : indices) {
        const auto& t = model.tensors[static_cast<size_t>(idx)];
        node.total_parameters += t.element_count;
        node.active_parameters += compute_active_params_for_tensor(t, hp);
        node.byte_size += t.byte_size;
        node.tensors.push_back(make_tensor_ref(model, idx));
        if (auto li = extract_layer_index(t.name)) {
            has_sub_layers = true;
            max_sub_layer = std::max(max_sub_layer, *li);
        }
    }
    if (has_sub_layers) {
        node.repeat_count = max_sub_layer + 1;
        node.layer_start = 0;
        node.layer_end = static_cast<int64_t>(max_sub_layer);
    }
    return node;
}

void build_backbone_graph(
    const ModelIR& model,
    const ArchitectureRule& rule,
    const ConfigReader& cfg,
    const std::vector<uint64_t>& backbone_indices,
    ArchitectureGraph& graph
) {
    auto& hp = graph.hyperparams;

    // Partition backbone tensors into: embeddings, per-layer, mtp, final_norm, lm_head, other
    std::vector<uint64_t> emb_tensors;
    std::vector<uint64_t> norm_tensors;
    std::vector<uint64_t> head_tensors;
    std::vector<uint64_t> mtp_tensors;
    std::map<uint64_t, std::vector<uint64_t>> by_layer;
    std::vector<uint64_t> unassigned;

    uint64_t max_seen_layer = 0;
    bool any_layer_seen = false;

    for (uint64_t idx : backbone_indices) {
        const auto& t = model.tensors[static_cast<size_t>(idx)];
        if (is_mtp_tensor(t.name)) {
            mtp_tensors.push_back(idx);
        } else if (auto li = extract_layer_index(t.name)) {
            by_layer[*li].push_back(idx);
            max_seen_layer = std::max(max_seen_layer, *li);
            any_layer_seen = true;
        } else if (is_embedding_tensor(t.name)) {
            emb_tensors.push_back(idx);
        } else if (is_lm_head_tensor(t.name)) {
            head_tensors.push_back(idx);
        } else if (is_final_norm_tensor(t.name)) {
            norm_tensors.push_back(idx);
        } else {
            unassigned.push_back(idx);
        }
    }

    uint64_t num_layers = hp.num_layers;
    if (num_layers == 0 && any_layer_seen) {
        num_layers = max_seen_layer + 1;
        hp.num_layers = num_layers;
    }

    std::string prev_node_id;
    auto push_main_node = [&](GraphNode node, std::string edge_label = "hidden_states") {
        if (!prev_node_id.empty()) {
            graph.edges.push_back(GraphEdge{prev_node_id, node.id, std::move(edge_label), false});
        }
        prev_node_id = node.id;
        graph.nodes.push_back(std::move(node));
    };

    // 1. Embedding node
    if (!emb_tensors.empty()) {
        GraphNode emb;
        emb.id = "embedding";
        emb.label = "Token Embedding";
        emb.op = "embedding";
        emb.kind = "embedding";
        emb.role = "Maps input token IDs to dense hidden representations";
        for (uint64_t idx : emb_tensors) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            emb.total_parameters += t.element_count;
            emb.active_parameters += t.element_count;
            emb.byte_size += t.byte_size;
            emb.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_main_node(std::move(emb), "token_ids");
    }

    // 2. Determine per-layer block template sequence
    std::vector<std::string> layer_sequence;
    if (rule.pattern_mode == "pattern_string") {
        std::string pat = hp.hybrid_override_pattern;
        if (pat.empty() && !rule.pattern_config_key.empty()) {
            if (auto s = cfg.str(rule.pattern_config_key.c_str())) {
                pat = std::string(*s);
            }
        }
        for (char c : pat) {
            if (const auto it = rule.symbol_map.find(c); it != rule.symbol_map.end()) {
                layer_sequence.push_back(it->second);
            }
        }
        if (!layer_sequence.empty()) {
            num_layers = layer_sequence.size();
            hp.num_layers = num_layers;
        }
    } else if (rule.pattern_mode == "repeating_cycle") {
        std::vector<std::string> cycle = rule.default_cycle;
        if (hp.full_attention_interval >= 2 && cycle.size() >= 2) {
            const std::string lin_block = cycle.front();
            const std::string attn_block = cycle.back();
            cycle.clear();
            for (uint64_t k = 0; k + 1 < hp.full_attention_interval; ++k) {
                cycle.push_back(lin_block);
            }
            cycle.push_back(attn_block);
        }
        if (!cycle.empty() && num_layers > 0) {
            layer_sequence.reserve(static_cast<size_t>(num_layers));
            for (uint64_t i = 0; i < num_layers; ++i) {
                layer_sequence.push_back(cycle[static_cast<size_t>(i % cycle.size())]);
            }
        }
    } else {
        // uniform
        if (!rule.uniform_block.empty() && num_layers > 0) {
            layer_sequence.assign(static_cast<size_t>(num_layers), rule.uniform_block);
        }
    }

    // Recount exact attention / mamba / deltanet / moe layers from the reconstructed sequence
    uint64_t seq_attn = 0;
    uint64_t seq_mamba = 0;
    uint64_t seq_deltanet = 0;
    uint64_t seq_moe = 0;
    for (const auto& blk_id : layer_sequence) {
        const auto it = rule.block_templates.find(blk_id);
        if (it == rule.block_templates.end()) continue;
        const auto& k = it->second.kind;
        if (k == "attention" || k == "transformer" || k == "moe_transformer") ++seq_attn;
        if (k == "mamba2") ++seq_mamba;
        if (k == "gated_deltanet") ++seq_deltanet;
        if (k == "moe" || k == "moe_transformer") ++seq_moe;
    }
    if (!layer_sequence.empty()) {
        hp.attention_layer_count = seq_attn;
        hp.mamba_layer_count = seq_mamba;
        hp.deltanet_layer_count = seq_deltanet;
        hp.moe_layer_count = seq_moe;
    }

    // 3. Collapse layers into Macro-Cycles (for repeating_cycle) or Run-Length Groups (× N)
    if (rule.pattern_mode == "repeating_cycle" && !layer_sequence.empty()) {
        const uint64_t cycle_len =
            (hp.full_attention_interval >= 2) ? hp.full_attention_interval : 4ULL;
        const uint64_t full_cycles = layer_sequence.size() / static_cast<size_t>(cycle_len);

        if (full_cycles >= 2 && full_cycles * cycle_len == layer_sequence.size()) {
            const std::string& lin_id = layer_sequence[0];
            const std::string& attn_id = layer_sequence[static_cast<size_t>(cycle_len - 1)];
            const auto lin_it = rule.block_templates.find(lin_id);
            const auto attn_it = rule.block_templates.find(attn_id);
            const std::string lin_lbl =
                (lin_it != rule.block_templates.end() && !lin_it->second.label.empty())
                    ? lin_it->second.label
                    : lin_id;
            const std::string attn_lbl =
                (attn_it != rule.block_templates.end() && !attn_it->second.label.empty())
                    ? attn_it->second.label
                    : attn_id;

            // Collapse into a single collapsible macro-cycle node: `K × [(C-1) × Linear → 1 × Attn]`
            GraphNode macro;
            macro.id = "macro_cycle_0";
            macro.label = std::to_string(full_cycles) + "x Hybrid Macro-Cycle (" +
                          std::to_string(cycle_len - 1) + "x " + lin_lbl + " -> 1x " + attn_lbl + ")";
            macro.op = "macro_cycle";
            macro.kind = "hybrid_cycle";
            macro.role = "Repeating hybrid macro-cycle spanning all " +
                         std::to_string(layer_sequence.size()) + " layers";
            macro.repeat_count = full_cycles;
            macro.layer_start = 0;
            macro.layer_end = static_cast<int64_t>(layer_sequence.size() - 1);

            // Group tensors by position within cycle (0..cycle_len-2 -> linear, cycle_len-1 -> attn)
            std::vector<uint64_t> lin_tensors;
            std::vector<uint64_t> attn_tensors;
            for (const auto& [lidx, tlist] : by_layer) {
                if (lidx % cycle_len == cycle_len - 1) {
                    attn_tensors.insert(attn_tensors.end(), tlist.begin(), tlist.end());
                } else {
                    lin_tensors.insert(lin_tensors.end(), tlist.begin(), tlist.end());
                }
            }

            if (lin_it != rule.block_templates.end()) {
                GraphNode lin_group = build_layer_group_node(
                    lin_it->second,
                    "macro_cycle_0.linear",
                    cycle_len - 1,
                    0,
                    static_cast<int64_t>(cycle_len - 2),
                    model,
                    lin_tensors,
                    hp
                );
                macro.total_parameters += lin_group.total_parameters;
                macro.active_parameters += lin_group.active_parameters;
                macro.byte_size += lin_group.byte_size;
                macro.children.push_back(std::move(lin_group));
            }
            if (attn_it != rule.block_templates.end()) {
                GraphNode attn_group = build_layer_group_node(
                    attn_it->second,
                    "macro_cycle_0.attention",
                    1,
                    static_cast<int64_t>(cycle_len - 1),
                    static_cast<int64_t>(cycle_len - 1),
                    model,
                    attn_tensors,
                    hp
                );
                macro.total_parameters += attn_group.total_parameters;
                macro.active_parameters += attn_group.active_parameters;
                macro.byte_size += attn_group.byte_size;
                macro.children.push_back(std::move(attn_group));
            }
            macro.internal_edges.push_back(
                GraphEdge{"macro_cycle_0.linear", "macro_cycle_0.attention", "hidden_states", false}
            );
            push_main_node(std::move(macro));
        } else {
            // Fall through to standard run-length grouping
            size_t i = 0;
            size_t group_idx = 0;
            while (i < layer_sequence.size()) {
                size_t j = i + 1;
                while (j < layer_sequence.size() && layer_sequence[j] == layer_sequence[i]) {
                    ++j;
                }
                const auto it = rule.block_templates.find(layer_sequence[i]);
                if (it != rule.block_templates.end()) {
                    std::vector<uint64_t> grp_tensors;
                    for (size_t l = i; l < j; ++l) {
                        if (auto lit = by_layer.find(l); lit != by_layer.end()) {
                            grp_tensors.insert(
                                grp_tensors.end(), lit->second.begin(), lit->second.end()
                            );
                        }
                    }
                    push_main_node(build_layer_group_node(
                        it->second,
                        "layer_group_" + std::to_string(group_idx++),
                        static_cast<uint64_t>(j - i),
                        static_cast<int64_t>(i),
                        static_cast<int64_t>(j - 1),
                        model,
                        grp_tensors,
                        hp
                    ));
                }
                i = j;
            }
        }
    } else {
        // Run-length collapse consecutive identical block types (`× N`)
        size_t i = 0;
        size_t group_idx = 0;
        while (i < layer_sequence.size()) {
            size_t j = i + 1;
            while (j < layer_sequence.size() && layer_sequence[j] == layer_sequence[i]) {
                ++j;
            }
            const auto it = rule.block_templates.find(layer_sequence[i]);
            if (it != rule.block_templates.end()) {
                std::vector<uint64_t> grp_tensors;
                for (size_t l = i; l < j; ++l) {
                    if (auto lit = by_layer.find(l); lit != by_layer.end()) {
                        grp_tensors.insert(
                            grp_tensors.end(), lit->second.begin(), lit->second.end()
                        );
                    }
                }
                push_main_node(build_layer_group_node(
                    it->second,
                    "layer_group_" + std::to_string(group_idx++),
                    static_cast<uint64_t>(j - i),
                    static_cast<int64_t>(i),
                    static_cast<int64_t>(j - 1),
                    model,
                    grp_tensors,
                    hp
                ));
            }
            i = j;
        }
    }

    // 4. Final Norm
    if (!norm_tensors.empty()) {
        GraphNode fn;
        fn.id = "final_norm";
        fn.label = "Final RMSNorm";
        fn.op = "rmsnorm";
        fn.kind = "norm";
        fn.role = "Final residual stream normalization before LM head";
        for (uint64_t idx : norm_tensors) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            fn.total_parameters += t.element_count;
            fn.active_parameters += t.element_count;
            fn.byte_size += t.byte_size;
            fn.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_main_node(std::move(fn));
    }

    // 5. LM Head
    if (!head_tensors.empty()) {
        GraphNode head;
        head.id = "lm_head";
        head.label = "LM Head (Vocab Projection)";
        head.op = "linear";
        head.kind = "head";
        head.role = "Projects final hidden states to vocabulary logits";
        for (uint64_t idx : head_tensors) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            head.total_parameters += t.element_count;
            head.active_parameters += t.element_count;
            head.byte_size += t.byte_size;
            head.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_main_node(std::move(head), "logits");
    }

    // 6. Optional MTP (Multi-Token Prediction) heads subgraph (e.g., NemotronH / DeepSeek-V3)
    if (!mtp_tensors.empty()) {
        graph.subgraphs.push_back(build_subgraph_cluster(
            "mtp_head",
            "Multi-Token Prediction (MTP) Head",
            "mtp",
            "Speculative multi-token prediction head(s)",
            model,
            mtp_tensors,
            hp
        ));
    }

    // 7. Attach any remaining non-layer auxiliary backbone tensors so zero tensors are dropped
    if (!unassigned.empty()) {
        graph.subgraphs.push_back(build_subgraph_cluster(
            "auxiliary_tensors",
            "Auxiliary / Positional & Buffer Tensors",
            "auxiliary",
            "Non-layer buffers, precomputed RoPE frequencies, or adapter weights",
            model,
            unassigned,
            hp
        ));
    }
}

void partition_diffusers_subgraphs(
    const ModelIR& model,
    const std::vector<uint64_t>& all_indices,
    ArchitectureGraph& graph,
    std::vector<uint64_t>& out_denoiser_indices
) {
    std::vector<uint64_t> vae_idx;
    std::vector<uint64_t> te1_idx;
    std::vector<uint64_t> te2_idx;
    std::vector<uint64_t> te3_idx;

    for (uint64_t idx : all_indices) {
        const std::string l = to_lower_ascii(model.tensors[static_cast<size_t>(idx)].name);
        if (l.starts_with("vae.") || l.starts_with("first_stage_model.")) {
            vae_idx.push_back(idx);
        } else if (l.starts_with("text_encoder_3.")) {
            te3_idx.push_back(idx);
        } else if (l.starts_with("text_encoder_2.")) {
            te2_idx.push_back(idx);
        } else if (l.starts_with("text_encoder.") || l.starts_with("cond_stage_model.")) {
            te1_idx.push_back(idx);
        } else {
            out_denoiser_indices.push_back(idx);
        }
    }

    if (!vae_idx.empty()) {
        graph.hyperparams.has_vae = true;
        graph.subgraphs.push_back(build_subgraph_cluster(
            "vae",
            "VAE Autoencoder (Latent <-> Pixel)",
            "vae",
            "Encodes/decodes RGB pixels to/from compressed latent space",
            model,
            vae_idx,
            graph.hyperparams
        ));
    }
    if (!te1_idx.empty()) {
        graph.hyperparams.has_text_encoder = true;
        graph.subgraphs.push_back(build_subgraph_cluster(
            "text_encoder",
            "Text Encoder 1 (CLIP)",
            "text_encoder",
            "Encodes text prompt into pooled and sequence conditioning embeddings",
            model,
            te1_idx,
            graph.hyperparams
        ));
    }
    if (!te2_idx.empty()) {
        graph.hyperparams.has_text_encoder = true;
        graph.subgraphs.push_back(build_subgraph_cluster(
            "text_encoder_2",
            "Text Encoder 2 (T5-XXL / OpenCLIP)",
            "text_encoder",
            "Secondary high-capacity text prompt conditioning encoder",
            model,
            te2_idx,
            graph.hyperparams
        ));
    }
    if (!te3_idx.empty()) {
        graph.hyperparams.has_text_encoder = true;
        graph.subgraphs.push_back(build_subgraph_cluster(
            "text_encoder_3",
            "Text Encoder 3 (T5-XXL)",
            "text_encoder",
            "Tertiary text prompt conditioning encoder (e.g., SD3.5)",
            model,
            te3_idx,
            graph.hyperparams
        ));
    }
}

std::optional<uint64_t> extract_named_block_index(std::string_view name, std::string_view marker) noexcept {
    const size_t pos = name.find(marker);
    if (pos == std::string_view::npos) return std::nullopt;
    const size_t start = pos + marker.size();
    size_t end = start;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) ++end;
    if (end == start) return std::nullopt;
    uint64_t val = 0;
    const auto [ptr, ec] = std::from_chars(name.data() + start, name.data() + end, val);
    if (ec == std::errc{} && ptr == name.data() + end) return val;
    return std::nullopt;
}

void build_diffusion_dit_graph(
    const ModelIR& model,
    const ArchitectureRule& rule,
    const std::vector<uint64_t>& all_indices,
    ArchitectureGraph& graph
) {
    graph.hyperparams.is_diffusion = true;
    std::vector<uint64_t> denoiser_idx;
    partition_diffusers_subgraphs(model, all_indices, graph, denoiser_idx);

    std::vector<uint64_t> cond_in;
    std::vector<uint64_t> double_tensors;
    std::vector<uint64_t> single_tensors;
    std::vector<uint64_t> final_out;
    uint64_t max_double = 0;
    bool seen_double = false;
    uint64_t max_single = 0;
    bool seen_single = false;

    for (uint64_t idx : denoiser_idx) {
        const std::string l = to_lower_ascii(model.tensors[static_cast<size_t>(idx)].name);
        if (auto li = extract_named_block_index(l, "double_blocks.")) {
            seen_double = true;
            max_double = std::max(max_double, *li);
            double_tensors.push_back(idx);
        } else if (auto li2 = extract_named_block_index(l, "transformer_blocks.")) {
            seen_double = true;
            max_double = std::max(max_double, *li2);
            double_tensors.push_back(idx);
        } else if (auto li3 = extract_named_block_index(l, "single_blocks.")) {
            seen_single = true;
            max_single = std::max(max_single, *li3);
            single_tensors.push_back(idx);
        } else if (auto li4 = extract_named_block_index(l, "single_transformer_blocks.")) {
            seen_single = true;
            max_single = std::max(max_single, *li4);
            single_tensors.push_back(idx);
        } else if (l.find("final_layer") != std::string::npos ||
                   l.find("proj_out") != std::string::npos ||
                   l.find("norm_out") != std::string::npos) {
            final_out.push_back(idx);
        } else {
            cond_in.push_back(idx);
        }
    }

    const uint64_t n_double =
        graph.hyperparams.diffusion_double_layers > 0
            ? graph.hyperparams.diffusion_double_layers
            : (seen_double ? (max_double + 1) : 0);
    const uint64_t n_single =
        graph.hyperparams.diffusion_single_layers > 0
            ? graph.hyperparams.diffusion_single_layers
            : (seen_single ? (max_single + 1) : 0);
    graph.hyperparams.diffusion_double_layers = n_double;
    graph.hyperparams.diffusion_single_layers = n_single;
    graph.hyperparams.num_layers = n_double + n_single;
    graph.hyperparams.attention_layer_count = 0; // Non-autoregressive diffusion (no LLM KV cache)

    std::string prev_id;
    auto push_node = [&](GraphNode node, std::string elbl) {
        if (!prev_id.empty()) {
            graph.edges.push_back(GraphEdge{prev_id, node.id, std::move(elbl), false});
        }
        prev_id = node.id;
        graph.nodes.push_back(std::move(node));
    };

    if (!cond_in.empty()) {
        GraphNode cn;
        cn.id = "dit_conditioning";
        cn.label = "Latent Patchify + Timestep & Text Conditioning";
        cn.op = "conditioning";
        cn.kind = "embedding";
        cn.role = "Projects noisy latent patches (img_in/x_embedder), timestep, guidance, and text embeddings";
        for (uint64_t idx : cond_in) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            cn.total_parameters += t.element_count;
            cn.active_parameters += t.element_count;
            cn.byte_size += t.byte_size;
            cn.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_node(std::move(cn), "noisy_latents + prompt");
    }

    if (n_double > 0) {
        if (auto it = rule.block_templates.find("double_stream_block"); it != rule.block_templates.end()) {
            push_node(
                build_layer_group_node(
                    it->second,
                    "dit_double_blocks",
                    n_double,
                    0,
                    static_cast<int64_t>(n_double - 1),
                    model,
                    double_tensors,
                    graph.hyperparams
                ),
                "img_tokens + txt_tokens"
            );
        }
    }

    if (n_single > 0) {
        if (auto it = rule.block_templates.find("single_stream_block"); it != rule.block_templates.end()) {
            push_node(
                build_layer_group_node(
                    it->second,
                    "dit_single_blocks",
                    n_single,
                    static_cast<int64_t>(n_double),
                    static_cast<int64_t>(n_double + n_single - 1),
                    model,
                    single_tensors,
                    graph.hyperparams
                ),
                "concat([txt, img])"
            );
        }
    }

    if (!final_out.empty()) {
        GraphNode fn;
        fn.id = "dit_final_out";
        fn.label = "Final adaLN + Unpatchify Velocity/Noise Head";
        fn.op = "linear";
        fn.kind = "head";
        fn.role = "Projects denoised latent tokens back to latent image/video patches";
        for (uint64_t idx : final_out) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            fn.total_parameters += t.element_count;
            fn.active_parameters += t.element_count;
            fn.byte_size += t.byte_size;
            fn.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_node(std::move(fn), "predicted_velocity");
    }
}

void build_diffusion_unet_graph(
    const ModelIR& model,
    const ArchitectureRule& rule,
    const std::vector<uint64_t>& all_indices,
    ArchitectureGraph& graph
) {
    graph.hyperparams.is_diffusion = true;
    graph.hyperparams.attention_layer_count = 0;
    std::vector<uint64_t> denoiser_idx;
    partition_diffusers_subgraphs(model, all_indices, graph, denoiser_idx);

    std::vector<uint64_t> cond_in;
    std::vector<uint64_t> down_tensors;
    std::vector<uint64_t> mid_tensors;
    std::vector<uint64_t> up_tensors;
    std::vector<uint64_t> out_tensors;
    uint64_t max_down = 0, max_up = 0;
    bool seen_down = false, seen_up = false;

    for (uint64_t idx : denoiser_idx) {
        const std::string l = to_lower_ascii(model.tensors[static_cast<size_t>(idx)].name);
        if (auto li = extract_named_block_index(l, "down_blocks.")) {
            seen_down = true;
            max_down = std::max(max_down, *li);
            down_tensors.push_back(idx);
        } else if (auto li2 = extract_named_block_index(l, "input_blocks.")) {
            seen_down = true;
            max_down = std::max(max_down, *li2);
            down_tensors.push_back(idx);
        } else if (l.find("mid_block.") != std::string::npos || l.find("middle_block.") != std::string::npos) {
            mid_tensors.push_back(idx);
        } else if (auto li3 = extract_named_block_index(l, "up_blocks.")) {
            seen_up = true;
            max_up = std::max(max_up, *li3);
            up_tensors.push_back(idx);
        } else if (auto li4 = extract_named_block_index(l, "output_blocks.")) {
            seen_up = true;
            max_up = std::max(max_up, *li4);
            up_tensors.push_back(idx);
        } else if (l.find("conv_out") != std::string::npos || l.find("conv_norm_out") != std::string::npos) {
            out_tensors.push_back(idx);
        } else {
            cond_in.push_back(idx);
        }
    }

    std::string prev_id;
    auto push_node = [&](GraphNode node, std::string elbl) {
        if (!prev_id.empty()) {
            graph.edges.push_back(GraphEdge{prev_id, node.id, std::move(elbl), false});
        }
        prev_id = node.id;
        graph.nodes.push_back(std::move(node));
    };

    if (!cond_in.empty()) {
        GraphNode cn;
        cn.id = "unet_in";
        cn.label = "Conv In + Timestep / Class Conditioning";
        cn.op = "conditioning";
        cn.kind = "embedding";
        cn.role = "Projects noisy latent image channels and diffusion timestep embeddings";
        for (uint64_t idx : cond_in) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            cn.total_parameters += t.element_count;
            cn.active_parameters += t.element_count;
            cn.byte_size += t.byte_size;
            cn.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_node(std::move(cn), "noisy_latent");
    }

    if (seen_down) {
        if (auto it = rule.block_templates.find("unet_down_block"); it != rule.block_templates.end()) {
            push_node(
                build_layer_group_node(
                    it->second, "unet_down", max_down + 1, 0, static_cast<int64_t>(max_down),
                    model, down_tensors, graph.hyperparams
                ),
                "downsampled_features"
            );
        }
    }

    if (!mid_tensors.empty()) {
        if (auto it = rule.block_templates.find("unet_mid_block"); it != rule.block_templates.end()) {
            push_node(
                build_layer_group_node(
                    it->second, "unet_mid", 1, 0, 0, model, mid_tensors, graph.hyperparams
                ),
                "bottleneck"
            );
        }
    }

    if (seen_up) {
        if (auto it = rule.block_templates.find("unet_up_block"); it != rule.block_templates.end()) {
            push_node(
                build_layer_group_node(
                    it->second, "unet_up", max_up + 1, 0, static_cast<int64_t>(max_up),
                    model, up_tensors, graph.hyperparams
                ),
                "upsampled + U-Net skip"
            );
            if (seen_down) {
                graph.edges.push_back(
                    GraphEdge{"unet_down", "unet_up", "multi-scale U-Net skip concat", true}
                );
            }
        }
    }

    if (!out_tensors.empty()) {
        GraphNode on;
        on.id = "unet_out";
        on.label = "GroupNorm + Conv2D Out (Noise Prediction)";
        on.op = "conv2d";
        on.kind = "head";
        on.role = "Projects decoded latent features to predicted noise/velocity channels";
        for (uint64_t idx : out_tensors) {
            const auto& t = model.tensors[static_cast<size_t>(idx)];
            on.total_parameters += t.element_count;
            on.active_parameters += t.element_count;
            on.byte_size += t.byte_size;
            on.tensors.push_back(make_tensor_ref(model, idx));
        }
        push_node(std::move(on), "predicted_noise");
    }
}

} // namespace

Result<ArchitectureRule> parse_rule_json(std::string_view json_text) {
    auto doc_res = json::parse_strict_json(json_text);
    if (!doc_res) {
        return doc_res.status();
    }
    yyjson_val* root = doc_res.value().root();
    if (root == nullptr || !yyjson_is_obj(root)) {
        return Status::error(StatusCode::JsonError, "Architecture rule root must be a JSON object");
    }

    ArchitectureRule rule;
    if (auto s = json::get_str(yyjson_obj_get(root, "id"))) rule.id = std::string(*s);
    if (auto s = json::get_str(yyjson_obj_get(root, "name"))) rule.name = std::string(*s);
    if (auto s = json::get_str(yyjson_obj_get(root, "family"))) rule.family = std::string(*s);
    if (auto p = json::get_i64(yyjson_obj_get(root, "priority"))) rule.priority = static_cast<int>(*p);

    if (rule.id.empty() || rule.name.empty()) {
        return Status::error(StatusCode::JsonError, "Architecture rule missing required 'id' or 'name'");
    }

    if (yyjson_val* m = yyjson_obj_get(root, "match"); m != nullptr && yyjson_is_obj(m)) {
        read_str_array(yyjson_obj_get(m, "arch_patterns"), rule.arch_patterns);
        read_str_array(yyjson_obj_get(m, "config_any_keys"), rule.config_any_keys);
        read_str_array(yyjson_obj_get(m, "tensor_any_substrings"), rule.tensor_any_substrings);
        read_str_array(yyjson_obj_get(m, "tensor_all_substrings"), rule.tensor_all_substrings);
    }

    if (yyjson_val* mm = yyjson_obj_get(root, "multimodal"); mm != nullptr && yyjson_is_obj(mm)) {
        read_str_array(yyjson_obj_get(mm, "vision_prefixes"), rule.vision_prefixes);
        read_str_array(yyjson_obj_get(mm, "audio_prefixes"), rule.audio_prefixes);
        read_str_array(yyjson_obj_get(mm, "projector_prefixes"), rule.projector_prefixes);
    }

    if (yyjson_val* lp = yyjson_obj_get(root, "layer_pattern"); lp != nullptr && yyjson_is_obj(lp)) {
        if (auto s = json::get_str(yyjson_obj_get(lp, "mode"))) rule.pattern_mode = std::string(*s);
        if (auto s = json::get_str(yyjson_obj_get(lp, "block"))) rule.uniform_block = std::string(*s);
        if (auto s = json::get_str(yyjson_obj_get(lp, "config_key"))) {
            rule.pattern_config_key = std::string(*s);
        }
        if (auto s = json::get_str(yyjson_obj_get(lp, "interval_config_key"))) {
            rule.interval_config_key = std::string(*s);
        }
        read_str_array(yyjson_obj_get(lp, "default_cycle"), rule.default_cycle);

        if (yyjson_val* sm = yyjson_obj_get(lp, "symbol_map"); sm != nullptr && yyjson_is_obj(sm)) {
            size_t i = 0, n = 0;
            yyjson_val* k = nullptr;
            yyjson_val* v = nullptr;
            yyjson_obj_foreach(sm, i, n, k, v) {
                const std::string_view ks(yyjson_get_str(k), yyjson_get_len(k));
                if (ks.size() == 1) {
                    if (auto vs = json::get_str(v)) {
                        rule.symbol_map[ks[0]] = std::string(*vs);
                    }
                }
            }
        }
    }

    if (yyjson_val* bts = yyjson_obj_get(root, "block_templates"); bts != nullptr && yyjson_is_obj(bts)) {
        size_t i = 0, n = 0;
        yyjson_val* k = nullptr;
        yyjson_val* v = nullptr;
        yyjson_obj_foreach(bts, i, n, k, v) {
            if (!yyjson_is_obj(v)) continue;
            BlockTemplateRule tpl;
            tpl.id.assign(yyjson_get_str(k), yyjson_get_len(k));
            if (auto s = json::get_str(yyjson_obj_get(v, "label"))) tpl.label = std::string(*s);
            if (auto s = json::get_str(yyjson_obj_get(v, "kind"))) tpl.kind = std::string(*s);
            if (yyjson_val* hr = yyjson_obj_get(v, "has_residual"); hr != nullptr && yyjson_is_bool(hr)) {
                tpl.has_residual = yyjson_get_bool(hr);
            }

            if (yyjson_val* sns = yyjson_obj_get(v, "subnodes"); sns != nullptr && yyjson_is_arr(sns)) {
                size_t si = 0, sn = 0;
                yyjson_val* sv = nullptr;
                yyjson_arr_foreach(sns, si, sn, sv) {
                    if (!yyjson_is_obj(sv)) continue;
                    SubnodeRule sr;
                    if (auto s = json::get_str(yyjson_obj_get(sv, "id"))) sr.id = std::string(*s);
                    if (auto s = json::get_str(yyjson_obj_get(sv, "label"))) sr.label = std::string(*s);
                    if (auto s = json::get_str(yyjson_obj_get(sv, "op"))) sr.op = std::string(*s);
                    if (auto s = json::get_str(yyjson_obj_get(sv, "role"))) sr.role = std::string(*s);
                    read_str_array(yyjson_obj_get(sv, "tensor_match"), sr.tensor_match);
                    tpl.subnodes.push_back(std::move(sr));
                }
            }

            if (yyjson_val* eds = yyjson_obj_get(v, "edges"); eds != nullptr && yyjson_is_arr(eds)) {
                size_t ei = 0, en = 0;
                yyjson_val* ev = nullptr;
                yyjson_arr_foreach(eds, ei, en, ev) {
                    if (!yyjson_is_obj(ev)) continue;
                    GraphEdge ge;
                    if (auto s = json::get_str(yyjson_obj_get(ev, "from"))) ge.from = std::string(*s);
                    if (auto s = json::get_str(yyjson_obj_get(ev, "to"))) ge.to = std::string(*s);
                    if (auto s = json::get_str(yyjson_obj_get(ev, "label"))) ge.label = std::string(*s);
                    if (yyjson_val* ir = yyjson_obj_get(ev, "is_residual"); ir != nullptr && yyjson_is_bool(ir)) {
                        ge.is_residual = yyjson_get_bool(ir);
                    }
                    tpl.edges.push_back(std::move(ge));
                }
            }

            rule.block_templates[tpl.id] = std::move(tpl);
        }
    }

    return rule;
}

Result<RuleSet> load_rules_from_directory(std::string_view utf8_rules_dir) {
    auto files_res = platform::list_utf8_dir_regular_files(utf8_rules_dir);
    if (!files_res) {
        return files_res.status();
    }

    RuleSet rs;
    for (const auto& name : files_res.value()) {
        if (!to_lower_ascii(name).ends_with(".json")) {
            continue;
        }
        auto full_res = platform::join_utf8_sibling_path(utf8_rules_dir, name);
        if (!full_res) continue;

        auto src_res = platform::open_file_utf8(full_res.value());
        if (!src_res) {
            return src_res.status();
        }
        auto& src = *src_res.value();
        if (src.size() == 0 || src.size() > 8ULL * 1024ULL * 1024ULL) {
            continue;
        }
        auto span_res = src.map_slice(0, static_cast<size_t>(src.size()));
        if (!span_res) {
            return span_res.status();
        }
        const std::string_view sv(
            reinterpret_cast<const char*>(span_res.value().data()),
            span_res.value().size()
        );
        auto rule_res = parse_rule_json(sv);
        if (!rule_res) {
            return Status::error(
                rule_res.status().code(),
                "Error in rule file '" + name + "': " + rule_res.status().message()
            );
        }
        rs.rules.push_back(std::move(rule_res).value());
    }

    std::sort(
        rs.rules.begin(),
        rs.rules.end(),
        [](const ArchitectureRule& a, const ArchitectureRule& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            return a.id < b.id;
        }
    );
    return rs;
}

ArchHyperParams extract_hyperparams(const ModelIR& model) {
    ArchHyperParams hp;
    ConfigReader cfg(model);

    // Core dimensions
    if (auto v = cfg.u64("num_hidden_layers")) hp.num_layers = *v;
    else if (auto v2 = cfg.u64("n_layer")) hp.num_layers = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".block_count")) hp.num_layers = *v3;

    if (auto v = cfg.u64("hidden_size")) hp.hidden_size = *v;
    else if (auto v2 = cfg.u64("d_model")) hp.hidden_size = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".embedding_length")) hp.hidden_size = *v3;

    if (auto v = cfg.u64("vocab_size")) hp.vocab_size = *v;
    else if (auto v2 = gguf_meta_u64(model, ".vocab_size")) hp.vocab_size = *v2;

    // Attention / GQA / MLA
    if (auto v = cfg.u64("num_attention_heads")) hp.num_attention_heads = *v;
    else if (auto v2 = gguf_meta_u64(model, ".attention.head_count")) hp.num_attention_heads = *v2;

    if (auto v = cfg.u64("num_key_value_heads")) hp.num_kv_heads = *v;
    else if (auto v2 = gguf_meta_u64(model, ".attention.head_count_kv")) hp.num_kv_heads = *v2;
    else hp.num_kv_heads = hp.num_attention_heads;

    if (auto v = cfg.u64("head_dim")) hp.head_dim = *v;
    else if (auto v2 = gguf_meta_u64(model, ".attention.key_length")) hp.head_dim = *v2;
    else if (hp.hidden_size > 0 && hp.num_attention_heads > 0) {
        hp.head_dim = hp.hidden_size / hp.num_attention_heads;
    }

    if (auto v = cfg.u64("sliding_window")) hp.sliding_window = *v;
    else if (auto v2 = gguf_meta_u64(model, ".attention.sliding_window")) hp.sliding_window = *v2;

    if (auto v = cfg.u64("kv_lora_rank")) {
        hp.kv_lora_rank = *v;
        hp.is_mla = (*v > 0);
    } else if (auto v2 = gguf_meta_u64(model, ".attention.kv_lora_rank")) {
        hp.kv_lora_rank = *v2;
        hp.is_mla = (*v2 > 0);
    }
    if (auto v = cfg.u64("qk_rope_head_dim")) hp.qk_rope_head_dim = *v;
    if (auto v = cfg.f64("rope_theta")) hp.rope_theta = *v;
    else if (auto v2 = gguf_meta_f64(model, ".rope.freq_base")) hp.rope_theta = *v2;

    // MoE
    if (auto v = cfg.u64("num_local_experts")) hp.num_routed_experts = *v;
    else if (auto v2 = cfg.u64("n_routed_experts")) hp.num_routed_experts = *v2;
    else if (auto v3 = cfg.u64("num_experts")) hp.num_routed_experts = *v3;
    else if (auto v4 = gguf_meta_u64(model, ".expert_count")) hp.num_routed_experts = *v4;

    if (auto v = cfg.u64("num_experts_per_tok")) hp.num_active_experts = *v;
    else if (auto v2 = cfg.u64("num_selected_experts")) hp.num_active_experts = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".expert_used_count")) hp.num_active_experts = *v3;

    if (auto v = cfg.u64("n_shared_experts")) hp.num_shared_experts = *v;
    else if (auto v2 = cfg.u64("num_shared_experts")) hp.num_shared_experts = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".expert_shared_count")) hp.num_shared_experts = *v3;

    if (hp.num_routed_experts > 0) {
        hp.is_moe = true;
    }

    // Mamba-2 SSM
    if (auto v = cfg.u64("state_size")) hp.ssm_state_size = *v;
    else if (auto v2 = cfg.u64("ssm_state_size")) hp.ssm_state_size = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".ssm.state_size")) hp.ssm_state_size = *v3;

    if (auto v = cfg.u64("conv_kernel")) hp.ssm_conv_kernel = *v;
    else if (auto v2 = cfg.u64("d_conv")) hp.ssm_conv_kernel = *v2;
    else if (auto v3 = gguf_meta_u64(model, ".ssm.conv_kernel")) hp.ssm_conv_kernel = *v3;

    if (auto v = cfg.u64("num_heads")) hp.ssm_n_heads = *v;
    else if (auto v2 = cfg.u64("mamba_num_heads")) hp.ssm_n_heads = *v2;

    if (auto v = cfg.u64("head_dim")) hp.ssm_head_dim = *v;
    else if (auto v2 = cfg.u64("mamba_head_dim")) hp.ssm_head_dim = *v2;

    if (auto v = cfg.u64("n_groups")) hp.ssm_n_groups = *v;
    else if (auto v2 = gguf_meta_u64(model, ".ssm.group_count")) hp.ssm_n_groups = *v2;

    if (auto v = cfg.u64("intermediate_size")) hp.ssm_inner_size = *v;
    else if (auto v2 = gguf_meta_u64(model, ".ssm.inner_size")) hp.ssm_inner_size = *v2;

    if (hp.ssm_inner_size == 0 && hp.ssm_n_heads > 0 && hp.ssm_head_dim > 0) {
        hp.ssm_inner_size = hp.ssm_n_heads * hp.ssm_head_dim;
    } else if (hp.ssm_n_heads == 0 && hp.ssm_inner_size > 0 && hp.ssm_head_dim > 0) {
        hp.ssm_n_heads = hp.ssm_inner_size / hp.ssm_head_dim;
    }

    // Gated DeltaNet / Qwen3.5 Linear Attention
    if (auto v = cfg.u64("linear_num_key_heads")) hp.linear_num_k_heads = *v;
    if (auto v = cfg.u64("linear_num_value_heads")) hp.linear_num_v_heads = *v;
    if (auto v = cfg.u64("linear_key_head_dim")) hp.linear_key_head_dim = *v;
    if (auto v = cfg.u64("linear_value_head_dim")) hp.linear_value_head_dim = *v;
    if (auto v = cfg.u64("linear_conv_kernel_dim")) hp.linear_conv_kernel = *v;
    if (auto v = cfg.u64("full_attention_interval")) hp.full_attention_interval = *v;

    // Hybrid pattern
    if (auto s = cfg.str("hybrid_override_pattern")) {
        hp.hybrid_override_pattern = std::string(*s);
    } else if (auto s2 = gguf_meta_str(model, ".hybrid_override_pattern")) {
        hp.hybrid_override_pattern = std::string(*s2);
    }

    // Diffusion (MMDiT / DiT / UNet)
    if (auto v = cfg.u64("num_layers")) {
        hp.diffusion_double_layers = *v;
        if (hp.num_layers == 0) hp.num_layers = *v;
    }
    if (auto v = cfg.u64("num_single_layers")) {
        hp.diffusion_single_layers = *v;
        hp.is_diffusion = true;
    }
    if (auto v = cfg.u64("in_channels")) hp.diffusion_in_channels = *v;
    if (auto v = cfg.u64("joint_attention_dim")) {
        hp.diffusion_joint_attn_dim = *v;
        hp.is_diffusion = true;
    }
    if (auto v = cfg.u64("cross_attention_dim")) {
        hp.diffusion_cross_attn_dim = *v;
        hp.is_diffusion = true;
    }
    if (cfg.has_key("down_block_types") || cfg.has_key("up_block_types")) {
        hp.is_diffusion = true;
    }

    // Scan tensors to infer missing hyper-parameters (aux-loss-free bias, shared experts,
    // MLA projections, layer count, SSM heads/conv_kernel)
    uint64_t max_layer = 0;
    bool seen_layer = false;
    for (const auto& t : model.tensors) {
        if (auto li = extract_layer_index(t.name)) {
            seen_layer = true;
            max_layer = std::max(max_layer, *li);
        }
        if (contains_ci(t.name, "e_score_correction_bias") || contains_ci(t.name, "exp_probs_b")) {
            hp.has_aux_free_bias = true;
        }
        if (contains_ci(t.name, "shared_expert") || contains_ci(t.name, "shexp")) {
            if (hp.num_shared_experts == 0) hp.num_shared_experts = 1;
        }
        if (contains_ci(t.name, "kv_a_proj") || contains_ci(t.name, "attn_kv_a")) {
            hp.is_mla = true;
            if (hp.kv_lora_rank == 0 && t.dims.size() >= 2) {
                hp.kv_lora_rank = std::min(t.dims[0], t.dims[1]);
            }
        }
        if (hp.ssm_n_heads == 0 && (contains_ci(t.name, "A_log") || contains_ci(t.name, "ssm_a")) &&
            t.dims.size() == 1 && t.dims[0] > 0) {
            hp.ssm_n_heads = t.dims[0];
        }
        if (hp.ssm_conv_kernel == 0 && contains_ci(t.name, "conv1d.weight") && t.dims.size() >= 2) {
            hp.ssm_conv_kernel = t.dims.back();
        }
        if (hp.hidden_size == 0 && is_embedding_tensor(t.name) && t.dims.size() == 2) {
            hp.vocab_size = std::max(t.dims[0], t.dims[1]);
            hp.hidden_size = std::min(t.dims[0], t.dims[1]);
        }
    }
    if (hp.num_layers == 0 && seen_layer) {
        hp.num_layers = max_layer + 1;
    }

    return hp;
}

TreemapNode build_parameter_treemap(const ModelIR& model) {
    MutableTree root;
    root.name = model.model_name.empty() ? "model" : model.model_name;
    root.full_prefix = "";

    for (const auto& t : model.tensors) {
        root.tensor_count += 1;
        root.total_parameters += t.element_count;
        root.byte_size += t.byte_size;

        MutableTree* cur = &root;
        size_t pos = 0;
        while (pos < t.name.size()) {
            size_t sep = t.name.find_first_of("./", pos);
            if (sep == std::string::npos) {
                sep = t.name.size();
            }
            if (sep > pos) {
                std::string seg(t.name.data() + pos, sep - pos);
                auto& child = cur->children[seg];
                if (child.name.empty()) {
                    child.full_prefix = cur->full_prefix.empty()
                                            ? seg
                                            : (cur->full_prefix + "." + seg);
                    child.name = std::move(seg);
                }
                child.tensor_count += 1;
                child.total_parameters += t.element_count;
                child.byte_size += t.byte_size;
                cur = &child;
            }
            pos = sep + 1;
        }
    }

    return freeze_treemap(root);
}

ArchitectureGraph reconstruct_architecture_graph(
    const ModelIR& model,
    const RuleSet& ruleset
) {
    ArchitectureGraph graph;
    graph.hyperparams = extract_hyperparams(model);
    graph.treemap_root = build_parameter_treemap(model);
    graph.total_parameters = model.total_parameters;
    graph.total_weight_bytes = model.total_weight_bytes;

    // Compute active parameters per token across all tensors
    uint64_t active_total = 0;
    for (const auto& t : model.tensors) {
        active_total += compute_active_params_for_tensor(t, graph.hyperparams);
    }
    graph.active_parameters = active_total;

    ConfigReader cfg(model);

    std::vector<uint64_t> all_indices(model.tensors.size());
    for (size_t i = 0; i < model.tensors.size(); ++i) {
        all_indices[i] = static_cast<uint64_t>(i);
    }

    // Select highest-priority matching rule (skip multimodal_vlm when diffusion metadata is explicit
    // so Diffusers pipelines with image_encoder/vision_model go directly to their diffusion rule)
    const ArchitectureRule* matched = nullptr;
    for (const auto& rule : ruleset.rules) {
        if (graph.hyperparams.is_diffusion && rule.pattern_mode == "delegate_backbone") {
            continue;
        }
        if (rule_matches(rule, model, cfg, all_indices)) {
            matched = &rule;
            break;
        }
    }

    if (matched != nullptr && matched->pattern_mode == "delegate_backbone") {
        // Multimodal: partition vision / audio / projector / language backbone tensors
        std::vector<uint64_t> vision_idx;
        std::vector<uint64_t> audio_idx;
        std::vector<uint64_t> proj_idx;
        std::vector<uint64_t> lang_idx;

        for (uint64_t idx : all_indices) {
            const auto& name = model.tensors[static_cast<size_t>(idx)].name;
            if (starts_with_any_ci(name, matched->projector_prefixes)) {
                proj_idx.push_back(idx);
            } else if (starts_with_any_ci(name, matched->vision_prefixes)) {
                vision_idx.push_back(idx);
            } else if (starts_with_any_ci(name, matched->audio_prefixes)) {
                audio_idx.push_back(idx);
            } else {
                lang_idx.push_back(idx);
            }
        }

        if (!vision_idx.empty()) {
            graph.hyperparams.has_vision_encoder = true;
            graph.subgraphs.push_back(build_subgraph_cluster(
                "vision_encoder",
                "Vision Encoder Tower (ViT / C-RADIO)",
                "vision_encoder",
                "Encodes image/video patches into visual embeddings",
                model,
                vision_idx,
                graph.hyperparams
            ));
        }
        if (!audio_idx.empty()) {
            graph.hyperparams.has_audio_encoder = true;
            graph.subgraphs.push_back(build_subgraph_cluster(
                "audio_encoder",
                "Audio Encoder Tower",
                "audio_encoder",
                "Encodes audio spectrograms into acoustic embeddings",
                model,
                audio_idx,
                graph.hyperparams
            ));
        }
        if (!proj_idx.empty()) {
            graph.hyperparams.has_projector = true;
            graph.subgraphs.push_back(build_subgraph_cluster(
                "mm_projector",
                "Multimodal Projector / Merger",
                "projector",
                "Aligns vision/audio features into the language backbone hidden space",
                model,
                proj_idx,
                graph.hyperparams
            ));
        }

        // Delegate language backbone to the best non-multimodal rule
        const ArchitectureRule* backbone_rule = nullptr;
        for (const auto& rule : ruleset.rules) {
            if (rule.pattern_mode == "delegate_backbone") continue;
            if (rule_matches(rule, model, cfg, lang_idx)) {
                backbone_rule = &rule;
                break;
            }
        }

        graph.matched_rule_id = matched->id;
        graph.matched_rule_name =
            backbone_rule != nullptr
                ? (matched->name + " [" + backbone_rule->name + "]")
                : matched->name;
        graph.architecture_family = matched->family;
        graph.is_fallback = false;

        if (backbone_rule != nullptr) {
            if (backbone_rule->pattern_mode == "diffusion_dit") {
                build_diffusion_dit_graph(model, *backbone_rule, lang_idx, graph);
            } else if (backbone_rule->pattern_mode == "diffusion_unet") {
                build_diffusion_unet_graph(model, *backbone_rule, lang_idx, graph);
            } else {
                build_backbone_graph(model, *backbone_rule, cfg, lang_idx, graph);
            }
        }
        return graph;
    }

    if (matched != nullptr) {
        graph.matched_rule_id = matched->id;
        graph.matched_rule_name = matched->name;
        graph.architecture_family = matched->family;
        graph.is_fallback = false;
        if (matched->pattern_mode == "diffusion_dit") {
            build_diffusion_dit_graph(model, *matched, all_indices, graph);
        } else if (matched->pattern_mode == "diffusion_unet") {
            build_diffusion_unet_graph(model, *matched, all_indices, graph);
        } else {
            build_backbone_graph(model, *matched, cfg, all_indices, graph);
        }
        return graph;
    }

    // Graceful Fallback: cluster unknown architectures by top-level hierarchical prefix tree
    graph.matched_rule_id = "fallback_prefix_tree";
    graph.matched_rule_name = "Hierarchical Prefix Cluster (Fallback)";
    graph.architecture_family = "unknown";
    graph.is_fallback = true;

    for (size_t i = 0; i < graph.treemap_root.children.size(); ++i) {
        const auto& child = graph.treemap_root.children[i];
        GraphNode n;
        n.id = "cluster_" + std::to_string(i);
        n.label = child.name;
        n.op = "module_cluster";
        n.kind = "fallback";
        n.role = "Prefix-clustered tensor module (" + std::to_string(child.tensor_count) +
                 " tensors)";
        n.total_parameters = child.total_parameters;
        n.active_parameters = child.total_parameters;
        n.byte_size = child.byte_size;
        graph.nodes.push_back(std::move(n));
    }

    return graph;
}

} // namespace mv::graph
