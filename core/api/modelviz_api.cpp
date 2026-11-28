// SPDX-License-Identifier: AGPL-3.0-or-later

#include "modelviz.h"

#include "formats/loader.hpp"
#include "graph/memory_estimator.hpp"
#include "graph/rule_engine.hpp"
#include "hf/hf_client.hpp"
#include "model/model_ir.hpp"
#include "platform/file_source.hpp"
#include "platform/http_client.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <string>

struct mv_context {
    mutable std::mutex error_mutex;
    mv_status_code_t last_code = MV_STATUS_OK;
    std::string last_message;

    mv_status_code_t set_status(const mv::Status& st) noexcept {
        try {
            std::lock_guard<std::mutex> lock(error_mutex);
            last_code = st.c_code();
            last_message = st.message();
        } catch (...) {
            last_code = MV_STATUS_OUT_OF_MEMORY;
        }
        return st.c_code();
    }

    void clear_error() noexcept {
        std::lock_guard<std::mutex> lock(error_mutex);
        last_code = MV_STATUS_OK;
        last_message.clear();
    }
};

struct mv_model {
    mv::ModelIR ir;
    mutable std::mutex graph_cache_mutex;
    mutable bool has_cached_hyperparams = false;
    mutable std::string cached_rules_dir;
    mutable mv::graph::ArchHyperParams cached_hyperparams;

    const mv::graph::ArchHyperParams& get_or_build_hyperparams(std::string_view rules_dir) const {
        std::lock_guard<std::mutex> lock(graph_cache_mutex);
        if (has_cached_hyperparams && cached_rules_dir == rules_dir) {
            return cached_hyperparams;
        }
        mv::graph::RuleSet ruleset;
        if (auto rs = mv::graph::load_rules_from_directory(rules_dir)) {
            ruleset = std::move(rs).value();
        }
        const auto g = mv::graph::reconstruct_architecture_graph(ir, ruleset);
        cached_hyperparams = g.hyperparams;
        cached_rules_dir = std::string(rules_dir);
        has_cached_hyperparams = true;
        return cached_hyperparams;
    }
};

namespace {

mv::Result<mv::ParseOptions> convert_options(const mv_open_options_t* opts) {
    mv::ParseOptions out;
    if (opts == nullptr) {
        return out;
    }
    if (opts->struct_size != 0 && opts->struct_size < sizeof(mv_open_options_t)) {
        return mv::Status::error(
            mv::StatusCode::InvalidArgument,
            "mv_open_options_t.struct_size is smaller than expected ABI size (call mv_open_options_init)"
        );
    }
    out.file_backend = opts->file_backend;
    if (opts->format_hint != nullptr) {
        out.format_hint = opts->format_hint;
    }
    if (opts->hf_token != nullptr) {
        out.hf_token = opts->hf_token;
    }
    if (opts->hf_endpoint != nullptr && opts->hf_endpoint[0] != '\0') {
        out.hf_endpoint = opts->hf_endpoint;
    }
    if (opts->max_inline_array_elements > 0) {
        out.max_inline_array_elements = opts->max_inline_array_elements;
    }
    out.retain_full_arrays = opts->retain_full_arrays;
    return out;
}

mv::platform::FileBackendPreference convert_backend(mv_file_backend_t b) noexcept {
    switch (b) {
        case MV_FILE_BACKEND_MMAP: return mv::platform::FileBackendPreference::Mmap;
        case MV_FILE_BACKEND_STDIO: return mv::platform::FileBackendPreference::Stdio;
        default: return mv::platform::FileBackendPreference::Auto;
    }
}

template <typename Fn>
mv_status_code_t guard_abi(mv_context_t* ctx, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        if (ctx != nullptr) {
            return ctx->set_status(
                mv::Status::error(mv::StatusCode::OutOfMemory, "Out of memory")
            );
        }
        return MV_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        if (ctx != nullptr) {
            return ctx->set_status(
                mv::Status::error(mv::StatusCode::InternalError, ex.what())
            );
        }
        return MV_STATUS_INTERNAL_ERROR;
    } catch (...) {
        if (ctx != nullptr) {
            return ctx->set_status(
                mv::Status::error(mv::StatusCode::InternalError, "Unhandled internal C++ exception")
            );
        }
        return MV_STATUS_INTERNAL_ERROR;
    }
}

} // namespace

extern "C" {

void mv_open_options_init(mv_open_options_t* out_options) {
    if (out_options == nullptr) {
        return;
    }
    std::memset(out_options, 0, sizeof(*out_options));
    out_options->struct_size = sizeof(mv_open_options_t);
    out_options->file_backend = MV_FILE_BACKEND_AUTO;
    out_options->max_inline_array_elements = 64;
    out_options->retain_full_arrays = false;
}

uint32_t mv_abi_version(void) {
    return MV_ABI_VERSION;
}

const char* mv_version_string(void) {
    return "0.1.0";
}

const char* mv_status_string(mv_status_code_t code) {
    switch (code) {
        case MV_STATUS_OK: return "OK";
        case MV_STATUS_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case MV_STATUS_IO_ERROR: return "IO_ERROR";
        case MV_STATUS_OUT_OF_RANGE: return "OUT_OF_RANGE";
        case MV_STATUS_UNSUPPORTED_FORMAT: return "UNSUPPORTED_FORMAT";
        case MV_STATUS_CORRUPT_HEADER: return "CORRUPT_HEADER";
        case MV_STATUS_JSON_ERROR: return "JSON_ERROR";
        case MV_STATUS_HTTP_ERROR: return "HTTP_ERROR";
        case MV_STATUS_NOT_FOUND: return "NOT_FOUND";
        case MV_STATUS_OUT_OF_MEMORY: return "OUT_OF_MEMORY";
        case MV_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        default: return "UNKNOWN_STATUS";
    }
}

mv_status_code_t mv_context_create(mv_context_t** out_ctx) {
    if (out_ctx == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    auto* ctx = new (std::nothrow) mv_context();
    if (ctx == nullptr) {
        return MV_STATUS_OUT_OF_MEMORY;
    }
    *out_ctx = ctx;
    return MV_STATUS_OK;
}

void mv_context_destroy(mv_context_t* ctx) {
    delete ctx;
}

mv_status_code_t mv_context_last_error_code(const mv_context_t* ctx) {
    if (ctx == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(ctx->error_mutex);
    return ctx->last_code;
}

const char* mv_context_last_error_message(const mv_context_t* ctx) {
    if (ctx == nullptr) {
        return "Invalid NULL mv_context_t";
    }
    std::lock_guard<std::mutex> lock(ctx->error_mutex);
    return ctx->last_message.c_str();
}

mv_status_code_t mv_open_path(
    mv_context_t* ctx,
    const char* utf8_path,
    const mv_open_options_t* options,
    mv_model_t** out_model
) {
    if (ctx == nullptr || out_model == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_model = nullptr;
    if (utf8_path == nullptr || utf8_path[0] == '\0') {
        return ctx->set_status(
            mv::Status::error(mv::StatusCode::InvalidArgument, "utf8_path is NULL or empty")
        );
    }

    return guard_abi(ctx, [&]() -> mv_status_code_t {
        ctx->clear_error();
        auto popts_res = convert_options(options);
        if (!popts_res) {
            return ctx->set_status(popts_res.status());
        }
        auto res = mv::formats::open_local_path(utf8_path, popts_res.value());
        if (!res) {
            return ctx->set_status(res.status());
        }
        auto* model = new mv_model{std::move(res).value()};
        *out_model = model;
        return MV_STATUS_OK;
    });
}

mv_status_code_t mv_open_buffer(
    mv_context_t* ctx,
    const void* data,
    size_t size,
    const char* source_label,
    const mv_open_options_t* options,
    mv_model_t** out_model
) {
    if (ctx == nullptr || out_model == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_model = nullptr;
    if (data == nullptr && size > 0) {
        return ctx->set_status(
            mv::Status::error(mv::StatusCode::InvalidArgument, "Buffer pointer is NULL")
        );
    }

    return guard_abi(ctx, [&]() -> mv_status_code_t {
        ctx->clear_error();
        auto popts_res = convert_options(options);
        if (!popts_res) {
            return ctx->set_status(popts_res.status());
        }
        const std::string label =
            (source_label != nullptr && source_label[0] != '\0') ? source_label : "<buffer>";
        const std::span<const std::byte> bytes(
            static_cast<const std::byte*>(data), size
        );
        auto src = mv::platform::make_borrowed_buffer_source(bytes, label);
        auto res = mv::formats::open_random_access_source(*src, popts_res.value());
        if (!res) {
            return ctx->set_status(res.status());
        }
        auto* model = new mv_model{std::move(res).value()};
        *out_model = model;
        return MV_STATUS_OK;
    });
}

mv_status_code_t mv_open_fd(
    mv_context_t* ctx,
    int fd,
    const char* source_label,
    const mv_open_options_t* options,
    mv_model_t** out_model
) {
    if (ctx == nullptr || out_model == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_model = nullptr;
    if (fd < 0) {
        return ctx->set_status(
            mv::Status::error(mv::StatusCode::InvalidArgument, "Invalid negative file descriptor")
        );
    }

    return guard_abi(ctx, [&]() -> mv_status_code_t {
        ctx->clear_error();
        auto popts_res = convert_options(options);
        if (!popts_res) {
            return ctx->set_status(popts_res.status());
        }
        const auto& popts = popts_res.value();
        const std::string_view label =
            (source_label != nullptr) ? std::string_view(source_label) : std::string_view{};
        auto src_res = mv::platform::open_fd_source(
            fd, label, convert_backend(popts.file_backend)
        );
        if (!src_res) {
            return ctx->set_status(src_res.status());
        }
        auto res = mv::formats::open_random_access_source(*src_res.value(), popts);
        if (!res) {
            return ctx->set_status(res.status());
        }
        auto* model = new mv_model{std::move(res).value()};
        *out_model = model;
        return MV_STATUS_OK;
    });
}

mv_status_code_t mv_open_hf_repo(
    mv_context_t* ctx,
    const char* utf8_repo_or_url,
    const mv_open_options_t* options,
    mv_model_t** out_model
) {
    if (ctx == nullptr || out_model == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_model = nullptr;
    if (utf8_repo_or_url == nullptr || utf8_repo_or_url[0] == '\0') {
        return ctx->set_status(
            mv::Status::error(mv::StatusCode::InvalidArgument, "Hugging Face repo/URL is empty")
        );
    }

    return guard_abi(ctx, [&]() -> mv_status_code_t {
        ctx->clear_error();
        auto popts_res = convert_options(options);
        if (!popts_res) {
            return ctx->set_status(popts_res.status());
        }
        auto http_res = mv::platform::create_default_http_client();
        if (!http_res) {
            return ctx->set_status(http_res.status());
        }
        auto res = mv::hf::inspect_hf_repo(
            utf8_repo_or_url, *http_res.value(), popts_res.value()
        );
        if (!res) {
            return ctx->set_status(res.status());
        }
        auto* model = new mv_model{std::move(res).value()};
        *out_model = model;
        return MV_STATUS_OK;
    });
}

void mv_model_destroy(mv_model_t* model) {
    delete model;
}

mv_status_code_t mv_model_get_summary(
    const mv_model_t* model,
    mv_model_summary_t* out_summary
) {
    if (model == nullptr || out_summary == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    const auto& ir = model->ir;
    out_summary->format = ir.format;
    out_summary->format_version = ir.format_version;
    out_summary->source_label = ir.source_label.c_str();
    out_summary->architecture = ir.architecture.c_str();
    out_summary->model_name = ir.model_name.c_str();
    out_summary->tensor_count = ir.tensors.size();
    out_summary->shard_count = ir.shards.size();
    out_summary->metadata_kv_count = ir.metadata_kv_count;
    out_summary->total_parameters = ir.total_parameters;
    out_summary->total_weight_bytes = ir.total_weight_bytes;
    out_summary->header_bytes_parsed = ir.header_bytes_parsed;
    out_summary->network_requests = ir.network_requests;
    out_summary->network_bytes_fetched = ir.network_bytes_fetched;
    out_summary->has_config_json = ir.has_config_json;
    out_summary->config_had_nonstandard_json = ir.config_had_nonstandard_json;
    return MV_STATUS_OK;
}

uint64_t mv_model_tensor_count(const mv_model_t* model) {
    return model == nullptr ? 0 : static_cast<uint64_t>(model->ir.tensors.size());
}

mv_status_code_t mv_model_get_tensor(
    const mv_model_t* model,
    uint64_t index,
    mv_tensor_view_t* out_tensor
) {
    if (model == nullptr || out_tensor == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    if (index >= model->ir.tensors.size()) {
        return MV_STATUS_OUT_OF_RANGE;
    }
    const auto& t = model->ir.tensors[static_cast<size_t>(index)];
    std::memset(out_tensor, 0, sizeof(*out_tensor));
    out_tensor->name = t.name.c_str();
    out_tensor->dtype = t.dtype.c_str();
    out_tensor->shard_name = t.shard_name.c_str();
    out_tensor->n_dims = static_cast<uint32_t>(std::min<size_t>(t.dims.size(), 8));
    for (uint32_t i = 0; i < out_tensor->n_dims; ++i) {
        out_tensor->dims[i] = t.dims[i];
    }
    out_tensor->element_count = t.element_count;
    out_tensor->data_offset = t.data_offset;
    out_tensor->byte_size = t.byte_size;
    out_tensor->bits_per_weight = t.bits_per_weight;
    return MV_STATUS_OK;
}

const char* mv_model_get_sanitized_config_json(const mv_model_t* model) {
    if (model == nullptr || !model->ir.has_config_json) {
        return nullptr;
    }
    return model->ir.sanitized_config_json.c_str();
}

mv_status_code_t mv_model_to_json(
    const mv_model_t* model,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
) {
    if (model == nullptr || out_utf8_json == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_utf8_json = nullptr;
    if (out_length != nullptr) {
        *out_length = 0;
    }

    try {
        auto json_res = mv::serialize_model_to_json(model->ir, pretty);
        if (!json_res) {
            return json_res.status().c_code();
        }
        const std::string& s = json_res.value();
        char* buf = static_cast<char*>(std::malloc(s.size() + 1));
        if (buf == nullptr) {
            return MV_STATUS_OUT_OF_MEMORY;
        }
        std::memcpy(buf, s.data(), s.size());
        buf[s.size()] = '\0';
        *out_utf8_json = buf;
        if (out_length != nullptr) {
            *out_length = s.size();
        }
        return MV_STATUS_OK;
    } catch (...) {
        return MV_STATUS_INTERNAL_ERROR;
    }
}

void mv_string_free(char* str) {
    std::free(str);
}

void mv_memory_request_init(mv_memory_request_t* out_req) {
    if (out_req == nullptr) {
        return;
    }
    std::memset(out_req, 0, sizeof(*out_req));
    out_req->struct_size = sizeof(mv_memory_request_t);
    out_req->context_length = 4096;
    out_req->batch_size = 1;
    out_req->kv_cache_dtype = "F16";
    out_req->state_dtype = "F32";
}

mv_status_code_t mv_model_reconstruct_graph_json(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
) {
    if (model == nullptr || out_utf8_json == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_utf8_json = nullptr;
    if (out_length != nullptr) {
        *out_length = 0;
    }

    try {
        mv::graph::RuleSet ruleset;
        const std::string_view dir =
            (rules_dir_utf8 != nullptr && rules_dir_utf8[0] != '\0')
                ? std::string_view(rules_dir_utf8)
                : std::string_view("rules");
        if (auto rs = mv::graph::load_rules_from_directory(dir)) {
            ruleset = std::move(rs).value();
        }
        const auto graph = mv::graph::reconstruct_architecture_graph(model->ir, ruleset);
        auto json_res = mv::graph::serialize_graph_to_json(graph, pretty);
        if (!json_res) {
            return json_res.status().c_code();
        }
        const std::string& s = json_res.value();
        char* buf = static_cast<char*>(std::malloc(s.size() + 1));
        if (buf == nullptr) {
            return MV_STATUS_OUT_OF_MEMORY;
        }
        std::memcpy(buf, s.data(), s.size());
        buf[s.size()] = '\0';
        *out_utf8_json = buf;
        if (out_length != nullptr) {
            *out_length = s.size();
        }
        return MV_STATUS_OK;
    } catch (...) {
        return MV_STATUS_INTERNAL_ERROR;
    }
}

mv_status_code_t mv_model_estimate_memory(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    const mv_memory_request_t* request,
    mv_memory_estimate_t* out_estimate
) {
    if (model == nullptr || out_estimate == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    try {
        mv::graph::MemoryEstimateRequest req;
        if (request != nullptr) {
            if (request->struct_size != 0 && request->struct_size < sizeof(mv_memory_request_t)) {
                return MV_STATUS_INVALID_ARGUMENT;
            }
            req.context_length = request->context_length;
            req.batch_size = request->batch_size > 0 ? request->batch_size : 1;
            if (request->kv_cache_dtype != nullptr && request->kv_cache_dtype[0] != '\0') {
                req.kv_cache_dtype = request->kv_cache_dtype;
            }
            if (request->state_dtype != nullptr && request->state_dtype[0] != '\0') {
                req.state_dtype = request->state_dtype;
            }
        }

        const std::string_view dir =
            (rules_dir_utf8 != nullptr && rules_dir_utf8[0] != '\0')
                ? std::string_view(rules_dir_utf8)
                : std::string_view("rules");
        const auto& hp = model->get_or_build_hyperparams(dir);
        const auto est = mv::graph::estimate_runtime_memory(model->ir, hp, req);

        std::memset(out_estimate, 0, sizeof(*out_estimate));
        out_estimate->context_length = est.context_length;
        out_estimate->batch_size = est.batch_size;
        out_estimate->static_weight_bytes = est.static_weight_bytes;
        out_estimate->kv_cache_bytes = est.kv_cache_bytes;
        out_estimate->ssm_state_bytes = est.ssm_state_bytes;
        out_estimate->conv_state_bytes = est.conv_state_bytes;
        out_estimate->deltanet_state_bytes = est.deltanet_state_bytes;
        out_estimate->recurrent_state_bytes = est.recurrent_state_bytes;
        out_estimate->total_vram_bytes = est.total_vram_bytes;
        out_estimate->kv_bytes_per_token = est.kv_bytes_per_token;
        out_estimate->attention_layers_counted = est.attention_layers_counted;
        out_estimate->mamba_layers_counted = est.mamba_layers_counted;
        out_estimate->deltanet_layers_counted = est.deltanet_layers_counted;
        out_estimate->uses_mla_kv_compression = est.uses_mla_kv_compression;
        return MV_STATUS_OK;
    } catch (...) {
        return MV_STATUS_INTERNAL_ERROR;
    }
}

mv_status_code_t mv_model_estimate_memory_json(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    const mv_memory_request_t* request,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
) {
    if (model == nullptr || out_utf8_json == nullptr) {
        return MV_STATUS_INVALID_ARGUMENT;
    }
    *out_utf8_json = nullptr;
    if (out_length != nullptr) {
        *out_length = 0;
    }
    try {
        mv::graph::MemoryEstimateRequest req;
        if (request != nullptr) {
            if (request->struct_size != 0 && request->struct_size < sizeof(mv_memory_request_t)) {
                return MV_STATUS_INVALID_ARGUMENT;
            }
            req.context_length = request->context_length;
            req.batch_size = request->batch_size > 0 ? request->batch_size : 1;
            if (request->kv_cache_dtype != nullptr && request->kv_cache_dtype[0] != '\0') {
                req.kv_cache_dtype = request->kv_cache_dtype;
            }
            if (request->state_dtype != nullptr && request->state_dtype[0] != '\0') {
                req.state_dtype = request->state_dtype;
            }
        }
        const std::string_view dir =
            (rules_dir_utf8 != nullptr && rules_dir_utf8[0] != '\0')
                ? std::string_view(rules_dir_utf8)
                : std::string_view("rules");
        const auto& hp = model->get_or_build_hyperparams(dir);
        const auto est = mv::graph::estimate_runtime_memory(model->ir, hp, req);
        auto json_res = mv::graph::serialize_memory_estimate_to_json(est, pretty);
        if (!json_res) {
            return json_res.status().c_code();
        }
        const std::string& s = json_res.value();
        char* buf = static_cast<char*>(std::malloc(s.size() + 1));
        if (buf == nullptr) {
            return MV_STATUS_OUT_OF_MEMORY;
        }
        std::memcpy(buf, s.data(), s.size());
        buf[s.size()] = '\0';
        *out_utf8_json = buf;
        if (out_length != nullptr) {
            *out_length = s.size();
        }
        return MV_STATUS_OK;
    } catch (...) {
        return MV_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
