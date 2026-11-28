// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "graph/graph_ir.hpp"
#include "graph/memory_estimator.hpp"
#include "graph/rule_engine.hpp"
#include "model/model_ir.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mv::gui {

enum class UiTheme {
    Light,
    Dark,
};

// Minimal OS-injected callbacks so gui/ui_app.cpp compiles unchanged on Windows, macOS, and Linux.
struct UiPlatformCallbacks {
    std::function<std::optional<std::string>()> pick_file_utf8;
    std::function<std::optional<std::string>()> pick_folder_utf8;
    std::string rules_dir_utf8;
};

class ModelVizUiApp {
public:
    explicit ModelVizUiApp(UiPlatformCallbacks callbacks);
    ~ModelVizUiApp();

    ModelVizUiApp(const ModelVizUiApp&) = delete;
    ModelVizUiApp& operator=(const ModelVizUiApp&) = delete;

    // Configure Light (default) or Dark theme (call once after ImGui::CreateContext() and on toggle).
    static void apply_theme(UiTheme theme = UiTheme::Light);

    [[nodiscard]] UiTheme current_theme() const noexcept { return theme_; }
    void get_clear_color(float out_rgba[4]) const noexcept;

    // Queue opening a local file/directory (e.g., from CLI arg or OS drag-and-drop).
    void open_local_async(std::string utf8_path);
    void open_hf_async(std::string repo_or_url, std::string hf_token);

    // Render one full-window frame of the ModelViz UI.
    void render_frame();

private:
    struct AsyncLoadResult {
        bool success = false;
        std::string error_message;
        ModelIR model;
        graph::ArchitectureGraph graph;
    };

    void poll_async_result();
    void load_demo_preset(int preset_idx);
    void rebuild_tensor_filter();
    void render_top_toolbar();
    void render_summary_strip();
    void render_graph_tab();
    void render_graph_node_card(const graph::GraphNode& node, int depth);
    void render_inspector_drawer();
    void render_memory_tab();
    void render_treemap_tab();
    void render_explorer_tab();
    const graph::GraphNode* find_selected_node() const;

    UiPlatformCallbacks callbacks_;
    graph::RuleSet ruleset_;
    UiTheme theme_ = UiTheme::Light;

    ModelIR model_;
    graph::ArchitectureGraph graph_;
    std::string selected_node_id_;
    std::unordered_map<std::string, bool> expanded_nodes_;

    // Toolbar inputs
    char path_input_[1024] = {};
    char hf_token_input_[256] = {};
    char tensor_search_[256] = {};
    int selected_dtype_idx_ = 0;
    std::vector<std::string> dtype_filter_items_;
    std::vector<size_t> filtered_tensor_indices_;

    // Memory calculator controls
    float ctx_log2_ = 15.0f; // 2^15 = 32,768 tokens (range 10..20 => 1K..1M)
    int batch_size_ = 1;
    int kv_dtype_idx_ = 0;
    int state_dtype_idx_ = 0;

    // Treemap drill-down breadcrumb indices (child indices from treemap_root)
    std::vector<size_t> treemap_path_;

    // Async inspection state
    std::atomic<bool> loading_{false};
    std::string status_banner_;
    std::string error_banner_;
    std::mutex result_mutex_;
    std::optional<AsyncLoadResult> pending_result_;
    std::thread worker_;
};

} // namespace mv::gui
