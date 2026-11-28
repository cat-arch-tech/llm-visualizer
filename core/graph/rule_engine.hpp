// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "common/status.hpp"
#include "graph/graph_ir.hpp"
#include "model/model_ir.hpp"

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace mv::graph {

struct SubnodeRule {
    std::string id;
    std::string label;
    std::string op;
    std::string role;
    std::vector<std::string> tensor_match;
};

struct BlockTemplateRule {
    std::string id;
    std::string label;
    std::string kind;
    bool has_residual = true;
    std::vector<SubnodeRule> subnodes;
    std::vector<GraphEdge> edges;
};

struct ArchitectureRule {
    std::string id;
    std::string name;
    std::string family;
    int priority = 0;

    // Match predicates
    std::vector<std::string> arch_patterns;
    std::vector<std::string> config_any_keys;
    std::vector<std::string> tensor_any_substrings;
    std::vector<std::string> tensor_all_substrings;

    // Layer pattern specification
    std::string pattern_mode; // "uniform", "pattern_string", "repeating_cycle", "delegate_backbone"
    std::string uniform_block;
    std::string pattern_config_key;
    std::map<char, std::string> symbol_map;
    std::string interval_config_key;
    std::vector<std::string> default_cycle;

    // Multimodal prefix partitions
    std::vector<std::string> vision_prefixes;
    std::vector<std::string> audio_prefixes;
    std::vector<std::string> projector_prefixes;

    std::map<std::string, BlockTemplateRule> block_templates;
};

struct RuleSet {
    std::vector<ArchitectureRule> rules;
};

// Parse a single declarative JSON rule string and append it to a RuleSet.
[[nodiscard]] Result<ArchitectureRule> parse_rule_json(std::string_view json_text);

// Load all `*.json` declarative architecture rules from a UTF-8 directory (sorted by priority desc).
[[nodiscard]] Result<RuleSet> load_rules_from_directory(std::string_view utf8_rules_dir);

// Extract normalized architectural hyper-parameters from config.json, GGUF KVs, and tensor shapes.
[[nodiscard]] ArchHyperParams extract_hyperparams(const ModelIR& model);

// Build hierarchical prefix-clustered parameter treemap for any model (also used by fallback).
[[nodiscard]] TreemapNode build_parameter_treemap(const ModelIR& model);

// Reconstruct a collapsible ArchitectureGraph from ModelIR using loaded declarative rules,
// falling back gracefully to a prefix-clustered module tree when no rule matches.
[[nodiscard]] ArchitectureGraph reconstruct_architecture_graph(
    const ModelIR& model,
    const RuleSet& ruleset
);

} // namespace mv::graph
