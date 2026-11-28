/* SPDX-License-Identifier: AGPL-3.0-or-later */

#ifndef MODELVIZ_H
#define MODELVIZ_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(MV_STATIC_DEFINE)
#  define MV_API
#elif defined(_WIN32) || defined(__CYGWIN__)
#  if defined(MV_BUILDING_DLL)
#    define MV_API __declspec(dllexport)
#  else
#    define MV_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define MV_API __attribute__((visibility("default")))
#else
#  define MV_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MV_ABI_VERSION 1u

typedef struct mv_context mv_context_t;
typedef struct mv_model mv_model_t;

typedef enum mv_status_code {
    MV_STATUS_OK = 0,
    MV_STATUS_INVALID_ARGUMENT = 1,
    MV_STATUS_IO_ERROR = 2,
    MV_STATUS_OUT_OF_RANGE = 3,
    MV_STATUS_UNSUPPORTED_FORMAT = 4,
    MV_STATUS_CORRUPT_HEADER = 5,
    MV_STATUS_JSON_ERROR = 6,
    MV_STATUS_HTTP_ERROR = 7,
    MV_STATUS_NOT_FOUND = 8,
    MV_STATUS_OUT_OF_MEMORY = 9,
    MV_STATUS_INTERNAL_ERROR = 10
} mv_status_code_t;

typedef enum mv_format {
    MV_FORMAT_UNKNOWN = 0,
    MV_FORMAT_GGUF = 1,
    MV_FORMAT_SAFETENSORS_SINGLE = 2,
    MV_FORMAT_SAFETENSORS_SHARDED = 3,
    MV_FORMAT_HF_REMOTE_SAFETENSORS = 4
} mv_format_t;

typedef enum mv_file_backend {
    MV_FILE_BACKEND_AUTO = 0,
    MV_FILE_BACKEND_MMAP = 1,
    MV_FILE_BACKEND_STDIO = 2
} mv_file_backend_t;

typedef struct mv_open_options {
    uint32_t struct_size;
    mv_file_backend_t file_backend;
    /* Optional UTF-8 format hint ("gguf" or "safetensors") for buffer/fd inputs; NULL for auto. */
    const char* format_hint;
    /* Optional UTF-8 Hugging Face access token for gated repos; NULL falls back to HF_TOKEN env. */
    const char* hf_token;
    /* Optional UTF-8 custom Hugging Face endpoint (default: "https://huggingface.co"). */
    const char* hf_endpoint;
    /* Maximum elements retained inline for giant metadata arrays (0 = default 64). */
    uint32_t max_inline_array_elements;
    /* Retain full metadata arrays regardless of size when true. */
    bool retain_full_arrays;
} mv_open_options_t;

typedef struct mv_tensor_view {
    const char* name;
    const char* dtype;
    const char* shard_name;
    uint32_t n_dims;
    uint64_t dims[8];
    uint64_t element_count;
    uint64_t data_offset;
    uint64_t byte_size;
    double bits_per_weight;
} mv_tensor_view_t;

typedef struct mv_model_summary {
    mv_format_t format;
    uint32_t format_version;
    const char* source_label;
    const char* architecture;
    const char* model_name;
    uint64_t tensor_count;
    uint64_t shard_count;
    uint64_t metadata_kv_count;
    uint64_t total_parameters;
    uint64_t total_weight_bytes;
    uint64_t header_bytes_parsed;
    uint64_t network_requests;
    uint64_t network_bytes_fetched;
    bool has_config_json;
    bool config_had_nonstandard_json;
} mv_model_summary_t;

/* Initialize options struct with forward-compatible defaults. */
MV_API void mv_open_options_init(mv_open_options_t* out_options);

/* Library version and ABI version helpers. */
MV_API uint32_t mv_abi_version(void);
MV_API const char* mv_version_string(void);
MV_API const char* mv_status_string(mv_status_code_t code);

/* Context lifecycle and per-context error reporting (UTF-8).
 * Note: An mv_context_t* should not be mutated concurrently from multiple threads; the pointer
 * returned by mv_context_last_error_message() remains valid until the next call on the same ctx. */
MV_API mv_status_code_t mv_context_create(mv_context_t** out_ctx);
MV_API void mv_context_destroy(mv_context_t* ctx);
MV_API mv_status_code_t mv_context_last_error_code(const mv_context_t* ctx);
MV_API const char* mv_context_last_error_message(const mv_context_t* ctx);

/* Desktop & Mobile entry points: UTF-8 path, raw memory buffer, OS file descriptor, HF repo. */
MV_API mv_status_code_t mv_open_path(
    mv_context_t* ctx,
    const char* utf8_path,
    const mv_open_options_t* options,
    mv_model_t** out_model
);

MV_API mv_status_code_t mv_open_buffer(
    mv_context_t* ctx,
    const void* data,
    size_t size,
    const char* source_label,
    const mv_open_options_t* options,
    mv_model_t** out_model
);

MV_API mv_status_code_t mv_open_fd(
    mv_context_t* ctx,
    int fd,
    const char* source_label,
    const mv_open_options_t* options,
    mv_model_t** out_model
);

MV_API mv_status_code_t mv_open_hf_repo(
    mv_context_t* ctx,
    const char* utf8_repo_or_url,
    const mv_open_options_t* options,
    mv_model_t** out_model
);

MV_API void mv_model_destroy(mv_model_t* model);

/* Model inspection accessors (pointers valid for lifetime of mv_model_t). */
MV_API mv_status_code_t mv_model_get_summary(
    const mv_model_t* model,
    mv_model_summary_t* out_summary
);

MV_API uint64_t mv_model_tensor_count(const mv_model_t* model);

MV_API mv_status_code_t mv_model_get_tensor(
    const mv_model_t* model,
    uint64_t index,
    mv_tensor_view_t* out_tensor
);

/* Returns sanitized RFC 8259 config.json string if present, or NULL if unavailable. */
MV_API const char* mv_model_get_sanitized_config_json(const mv_model_t* model);

/* Serializes full model inspection report as UTF-8 JSON; free with mv_string_free(). */
MV_API mv_status_code_t mv_model_to_json(
    const mv_model_t* model,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
);

MV_API void mv_string_free(char* str);

/* -------------------------------------------------------------------------
 * Phase 2: Declarative Architecture Graph & Interactive Memory/State Estimator
 * ------------------------------------------------------------------------- */

typedef struct mv_memory_request {
    uint32_t struct_size;
    uint64_t context_length; /* e.g., 1024 .. 1048576 tokens */
    uint64_t batch_size;     /* default: 1 */
    const char* kv_cache_dtype; /* "F16", "BF16", "FP8", "Q8_0", "Q4_0", "F32" */
    const char* state_dtype;    /* "F32" (default) or "BF16" / "F16" */
} mv_memory_request_t;

typedef struct mv_memory_estimate {
    uint64_t context_length;
    uint64_t batch_size;
    uint64_t static_weight_bytes;
    uint64_t kv_cache_bytes;
    uint64_t ssm_state_bytes;
    uint64_t conv_state_bytes;
    uint64_t deltanet_state_bytes;
    uint64_t recurrent_state_bytes;
    uint64_t total_vram_bytes;
    uint64_t kv_bytes_per_token;
    uint64_t attention_layers_counted;
    uint64_t mamba_layers_counted;
    uint64_t deltanet_layers_counted;
    bool uses_mla_kv_compression;
} mv_memory_estimate_t;

MV_API void mv_memory_request_init(mv_memory_request_t* out_req);

/* Reconstruct collapsible architecture graph + parameter treemap using external JSON rules
 * from `rules_dir_utf8` (NULL falls back to "./rules" or prefix-tree fallback). Free with mv_string_free(). */
MV_API mv_status_code_t mv_model_reconstruct_graph_json(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
);

/* Estimate static weights + KV-cache (attention layers only) + constant recurrent state VRAM. */
MV_API mv_status_code_t mv_model_estimate_memory(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    const mv_memory_request_t* request,
    mv_memory_estimate_t* out_estimate
);

MV_API mv_status_code_t mv_model_estimate_memory_json(
    const mv_model_t* model,
    const char* rules_dir_utf8,
    const mv_memory_request_t* request,
    bool pretty,
    char** out_utf8_json,
    size_t* out_length
);

#ifdef __cplusplus
}
#endif

#endif /* MODELVIZ_H */
