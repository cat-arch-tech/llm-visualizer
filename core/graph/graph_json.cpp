// SPDX-License-Identifier: AGPL-3.0-or-later

#include "graph/graph_ir.hpp"
#include "graph/memory_estimator.hpp"
#include "yyjson.h"

#include <cstdlib>

namespace mv::graph {

namespace {

yyjson_mut_val* edge_to_yyjson(yyjson_mut_doc* doc, const GraphEdge& e) {
    yyjson_mut_val* obj = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_strncpy(doc, obj, "from", e.from.data(), e.from.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "to", e.to.data(), e.to.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "label", e.label.data(), e.label.size());
    yyjson_mut_obj_add_bool(doc, obj, "is_residual", e.is_residual);
    return obj;
}

yyjson_mut_val* node_to_yyjson(yyjson_mut_doc* doc, const GraphNode& n) {
    yyjson_mut_val* obj = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_strncpy(doc, obj, "id", n.id.data(), n.id.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "label", n.label.data(), n.label.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "op", n.op.data(), n.op.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "kind", n.kind.data(), n.kind.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "role", n.role.data(), n.role.size());
    yyjson_mut_obj_add_uint(doc, obj, "repeat_count", n.repeat_count);
    if (n.layer_start >= 0) {
        yyjson_mut_obj_add_sint(doc, obj, "layer_start", n.layer_start);
        yyjson_mut_obj_add_sint(doc, obj, "layer_end", n.layer_end);
    }
    yyjson_mut_obj_add_uint(doc, obj, "total_parameters", n.total_parameters);
    yyjson_mut_obj_add_uint(doc, obj, "active_parameters", n.active_parameters);
    yyjson_mut_obj_add_uint(doc, obj, "byte_size", n.byte_size);

    if (!n.attributes.empty()) {
        yyjson_mut_val* attrs = yyjson_mut_obj(doc);
        for (const auto& [k, v] : n.attributes) {
            yyjson_mut_obj_add(
                attrs,
                yyjson_mut_strncpy(doc, k.data(), k.size()),
                yyjson_mut_strncpy(doc, v.data(), v.size())
            );
        }
        yyjson_mut_obj_add_val(doc, obj, "attributes", attrs);
    }

    if (!n.tensors.empty()) {
        yyjson_mut_val* tarr = yyjson_mut_arr(doc);
        for (const auto& t : n.tensors) {
            yyjson_mut_val* to = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_uint(doc, to, "tensor_index", t.tensor_index);
            yyjson_mut_obj_add_strncpy(doc, to, "name", t.name.data(), t.name.size());
            yyjson_mut_obj_add_strncpy(doc, to, "dtype", t.dtype.data(), t.dtype.size());
            yyjson_mut_val* sh = yyjson_mut_arr(doc);
            for (uint64_t d : t.dims) yyjson_mut_arr_append(sh, yyjson_mut_uint(doc, d));
            yyjson_mut_obj_add_val(doc, to, "shape", sh);
            yyjson_mut_obj_add_uint(doc, to, "parameters", t.parameters);
            yyjson_mut_obj_add_uint(doc, to, "byte_size", t.byte_size);
            yyjson_mut_arr_append(tarr, to);
        }
        yyjson_mut_obj_add_val(doc, obj, "tensors", tarr);
    }

    if (!n.children.empty()) {
        yyjson_mut_val* carr = yyjson_mut_arr(doc);
        for (const auto& c : n.children) {
            yyjson_mut_arr_append(carr, node_to_yyjson(doc, c));
        }
        yyjson_mut_obj_add_val(doc, obj, "children", carr);
    }

    if (!n.internal_edges.empty()) {
        yyjson_mut_val* earr = yyjson_mut_arr(doc);
        for (const auto& e : n.internal_edges) {
            yyjson_mut_arr_append(earr, edge_to_yyjson(doc, e));
        }
        yyjson_mut_obj_add_val(doc, obj, "internal_edges", earr);
    }

    return obj;
}

yyjson_mut_val* treemap_to_yyjson(yyjson_mut_doc* doc, const TreemapNode& tm) {
    yyjson_mut_val* obj = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_strncpy(doc, obj, "name", tm.name.data(), tm.name.size());
    yyjson_mut_obj_add_strncpy(doc, obj, "prefix", tm.full_prefix.data(), tm.full_prefix.size());
    yyjson_mut_obj_add_uint(doc, obj, "tensor_count", tm.tensor_count);
    yyjson_mut_obj_add_uint(doc, obj, "total_parameters", tm.total_parameters);
    yyjson_mut_obj_add_uint(doc, obj, "byte_size", tm.byte_size);
    if (!tm.children.empty()) {
        yyjson_mut_val* arr = yyjson_mut_arr(doc);
        for (const auto& c : tm.children) {
            yyjson_mut_arr_append(arr, treemap_to_yyjson(doc, c));
        }
        yyjson_mut_obj_add_val(doc, obj, "children", arr);
    }
    return obj;
}

Result<std::string> write_doc(yyjson_mut_doc* doc, bool pretty) {
    const yyjson_write_flag flags = pretty ? YYJSON_WRITE_PRETTY_TWO_SPACES : YYJSON_WRITE_NOFLAG;
    size_t len = 0;
    yyjson_write_err err{};
    char* raw = yyjson_mut_write_opts(doc, flags, nullptr, &len, &err);
    yyjson_mut_doc_free(doc);
    if (raw == nullptr) {
        return Status::error(
            StatusCode::JsonError,
            err.msg != nullptr ? err.msg : "Failed to serialize Phase 2 JSON"
        );
    }
    std::string out(raw, len);
    std::free(raw);
    return out;
}

} // namespace

Result<std::string> serialize_graph_to_json(const ArchitectureGraph& graph, bool pretty) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (doc == nullptr) {
        return Status::error(StatusCode::OutOfMemory, "Failed allocating yyjson_mut_doc");
    }

    yyjson_mut_val* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_obj_add_strncpy(
        doc, root, "matched_rule_id", graph.matched_rule_id.data(), graph.matched_rule_id.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "matched_rule_name", graph.matched_rule_name.data(), graph.matched_rule_name.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "architecture_family", graph.architecture_family.data(), graph.architecture_family.size()
    );
    yyjson_mut_obj_add_bool(doc, root, "is_fallback", graph.is_fallback);
    yyjson_mut_obj_add_uint(doc, root, "total_parameters", graph.total_parameters);
    yyjson_mut_obj_add_uint(doc, root, "active_parameters", graph.active_parameters);
    yyjson_mut_obj_add_uint(doc, root, "total_weight_bytes", graph.total_weight_bytes);

    // Hyper-parameters summary
    const auto& hp = graph.hyperparams;
    yyjson_mut_val* hpo = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_uint(doc, hpo, "num_layers", hp.num_layers);
    yyjson_mut_obj_add_uint(doc, hpo, "hidden_size", hp.hidden_size);
    yyjson_mut_obj_add_uint(doc, hpo, "vocab_size", hp.vocab_size);
    yyjson_mut_obj_add_uint(doc, hpo, "attention_layer_count", hp.attention_layer_count);
    yyjson_mut_obj_add_uint(doc, hpo, "num_attention_heads", hp.num_attention_heads);
    yyjson_mut_obj_add_uint(doc, hpo, "num_kv_heads", hp.num_kv_heads);
    yyjson_mut_obj_add_uint(doc, hpo, "head_dim", hp.head_dim);
    yyjson_mut_obj_add_uint(doc, hpo, "sliding_window", hp.sliding_window);
    yyjson_mut_obj_add_bool(doc, hpo, "is_mla", hp.is_mla);
    yyjson_mut_obj_add_uint(doc, hpo, "kv_lora_rank", hp.kv_lora_rank);
    yyjson_mut_obj_add_bool(doc, hpo, "is_moe", hp.is_moe);
    yyjson_mut_obj_add_uint(doc, hpo, "num_routed_experts", hp.num_routed_experts);
    yyjson_mut_obj_add_uint(doc, hpo, "num_active_experts", hp.num_active_experts);
    yyjson_mut_obj_add_uint(doc, hpo, "num_shared_experts", hp.num_shared_experts);
    yyjson_mut_obj_add_bool(doc, hpo, "has_aux_free_bias", hp.has_aux_free_bias);
    yyjson_mut_obj_add_uint(doc, hpo, "mamba_layer_count", hp.mamba_layer_count);
    yyjson_mut_obj_add_uint(doc, hpo, "deltanet_layer_count", hp.deltanet_layer_count);
    yyjson_mut_obj_add_bool(doc, hpo, "has_vision_encoder", hp.has_vision_encoder);
    yyjson_mut_obj_add_bool(doc, hpo, "has_audio_encoder", hp.has_audio_encoder);
    yyjson_mut_obj_add_bool(doc, hpo, "has_projector", hp.has_projector);
    yyjson_mut_obj_add_bool(doc, hpo, "is_diffusion", hp.is_diffusion);
    yyjson_mut_obj_add_uint(doc, hpo, "diffusion_double_layers", hp.diffusion_double_layers);
    yyjson_mut_obj_add_uint(doc, hpo, "diffusion_single_layers", hp.diffusion_single_layers);
    yyjson_mut_obj_add_bool(doc, hpo, "has_vae", hp.has_vae);
    yyjson_mut_obj_add_bool(doc, hpo, "has_text_encoder", hp.has_text_encoder);
    yyjson_mut_obj_add_val(doc, root, "hyperparams", hpo);

    yyjson_mut_val* narr = yyjson_mut_arr(doc);
    for (const auto& n : graph.nodes) yyjson_mut_arr_append(narr, node_to_yyjson(doc, n));
    yyjson_mut_obj_add_val(doc, root, "nodes", narr);

    yyjson_mut_val* earr = yyjson_mut_arr(doc);
    for (const auto& e : graph.edges) yyjson_mut_arr_append(earr, edge_to_yyjson(doc, e));
    yyjson_mut_obj_add_val(doc, root, "edges", earr);

    yyjson_mut_val* sarr = yyjson_mut_arr(doc);
    for (const auto& sg : graph.subgraphs) yyjson_mut_arr_append(sarr, node_to_yyjson(doc, sg));
    yyjson_mut_obj_add_val(doc, root, "subgraphs", sarr);

    yyjson_mut_obj_add_val(doc, root, "treemap", treemap_to_yyjson(doc, graph.treemap_root));

    return write_doc(doc, pretty);
}

Result<std::string> serialize_memory_estimate_to_json(const MemoryEstimate& est, bool pretty) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (doc == nullptr) {
        return Status::error(StatusCode::OutOfMemory, "Failed allocating yyjson_mut_doc");
    }

    yyjson_mut_val* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_obj_add_uint(doc, root, "context_length", est.context_length);
    yyjson_mut_obj_add_uint(doc, root, "batch_size", est.batch_size);
    yyjson_mut_obj_add_strncpy(
        doc, root, "kv_cache_dtype", est.kv_cache_dtype.data(), est.kv_cache_dtype.size()
    );
    yyjson_mut_obj_add_strncpy(
        doc, root, "state_dtype", est.state_dtype.data(), est.state_dtype.size()
    );
    yyjson_mut_obj_add_uint(doc, root, "static_weight_bytes", est.static_weight_bytes);
    yyjson_mut_obj_add_uint(doc, root, "kv_cache_bytes", est.kv_cache_bytes);
    yyjson_mut_obj_add_uint(doc, root, "ssm_state_bytes", est.ssm_state_bytes);
    yyjson_mut_obj_add_uint(doc, root, "conv_state_bytes", est.conv_state_bytes);
    yyjson_mut_obj_add_uint(doc, root, "deltanet_state_bytes", est.deltanet_state_bytes);
    yyjson_mut_obj_add_uint(doc, root, "recurrent_state_bytes", est.recurrent_state_bytes);
    yyjson_mut_obj_add_uint(doc, root, "total_vram_bytes", est.total_vram_bytes);
    yyjson_mut_obj_add_uint(doc, root, "kv_bytes_per_token", est.kv_bytes_per_token);
    yyjson_mut_obj_add_uint(doc, root, "attention_layers_counted", est.attention_layers_counted);
    yyjson_mut_obj_add_uint(doc, root, "mamba_layers_counted", est.mamba_layers_counted);
    yyjson_mut_obj_add_uint(doc, root, "deltanet_layers_counted", est.deltanet_layers_counted);
    yyjson_mut_obj_add_bool(doc, root, "uses_mla_kv_compression", est.uses_mla_kv_compression);

    return write_doc(doc, pretty);
}

} // namespace mv::graph
