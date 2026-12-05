// SPDX-License-Identifier: AGPL-3.0-or-later

#include "modelviz.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "modelviz-cli v" << mv_version_string()
        << " (ABI v" << mv_abi_version() << ") — Local-First ML Model Inspector\n\n"
        << "Usage:\n"
        << "  " << prog << " <path-or-hf-repo> [options]\n\n"
        << "Targets:\n"
        << "  <local.gguf>                    Inspect GGUF v2/v3 header & tensor table (zero-copy)\n"
        << "  <local.safetensors>             Inspect single SafeTensors file + sibling config.json\n"
        << "  <dir | model.safetensors.index.json> Inspect sharded SafeTensors + config.json\n"
        << "  <owner/repo[@rev] | https://huggingface.co/...> Inspect remote HF headers via HTTP Range\n\n"
        << "Options:\n"
        << "  --hf                            Force interpreting target as a Hugging Face repo\n"
        << "  --json                          Output pretty-printed RFC 8259 JSON report\n"
        << "  --compact-json                  Output compact single-line RFC 8259 JSON report\n"
        << "  --graph                         Output reconstructed collapsible architecture graph JSON\n"
        << "  --rules-dir <dir>               Directory of external JSON architecture rules (default: ./rules)\n"
        << "  --ctx <tokens>                  Estimate runtime KV-cache & SSM state VRAM at context length\n"
        << "  --kv-dtype <dtype>              KV-cache dtype: F16, BF16, FP8, Q8_0, Q4_0, F32 (default: F16)\n"
        << "  --batch <B>                     Batch size for VRAM estimation (default: 1)\n"
        << "  --stdio                         Force portable FILE* stdio backend instead of mmap\n"
        << "  --hf-token <token>              Explicit Hugging Face token (overrides HF_TOKEN env)\n"
        << "  --hf-endpoint <url>             Custom Hugging Face Hub base URL\n"
        << "  --limit-tensors <N>             Max tensors shown in human summary (default: 20)\n"
        << "  --full-arrays                   Retain all metadata array elements without truncation\n"
        << "  -h, --help                      Show this help message\n";
}

std::string format_bytes(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= (1ULL << 30)) {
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
    if (params >= 1000000000ULL) {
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

const char* format_label(mv_format_t fmt) {
    switch (fmt) {
        case MV_FORMAT_GGUF: return "GGUF";
        case MV_FORMAT_SAFETENSORS_SINGLE: return "SafeTensors (Single)";
        case MV_FORMAT_SAFETENSORS_SHARDED: return "SafeTensors (Sharded)";
        case MV_FORMAT_HF_REMOTE_SAFETENSORS: return "Hugging Face Remote SafeTensors (HTTP Range)";
        default: return "Unknown";
    }
}

bool looks_like_hf_target(std::string_view target) {
    // Local-first guardrail: only trigger network requests automatically when an explicit
    // URL scheme (`https://`, `http://`, `hf://`) is provided; bare `owner/repo` requires `--hf`.
    return target.starts_with("https://") ||
           target.starts_with("http://") ||
           target.starts_with("hf://");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string target;
    bool force_hf = false;
    bool output_json = false;
    bool output_graph = false;
    bool pretty_json = true;
    uint64_t limit_tensors = 20;
    uint64_t ctx_tokens = 0;
    uint64_t batch_size = 1;
    std::string rules_dir;
    std::string kv_dtype = "F16";

    mv_open_options_t opts;
    mv_open_options_init(&opts);

    std::string hf_token_storage;
    std::string hf_endpoint_storage;

    struct CliTokenWiper {
        std::string& tok;
        ~CliTokenWiper() noexcept {
            volatile char* p = tok.data();
            for (size_t i = 0; i < tok.size(); ++i) {
                p[i] = '\0';
            }
            tok.clear();
        }
    } cli_token_wiper{hf_token_storage};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--hf") {
            force_hf = true;
        } else if (arg == "--json") {
            output_json = true;
            pretty_json = true;
        } else if (arg == "--compact-json") {
            output_json = true;
            pretty_json = false;
        } else if (arg == "--graph") {
            output_graph = true;
        } else if (arg == "--rules-dir" && i + 1 < argc) {
            rules_dir = argv[++i];
        } else if (arg == "--ctx" && i + 1 < argc) {
            ctx_tokens = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--kv-dtype" && i + 1 < argc) {
            kv_dtype = argv[++i];
        } else if (arg == "--batch" && i + 1 < argc) {
            batch_size = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--stdio") {
            opts.file_backend = MV_FILE_BACKEND_STDIO;
        } else if (arg == "--full-arrays") {
            opts.retain_full_arrays = true;
        } else if (arg == "--hf-token" && i + 1 < argc) {
            hf_token_storage = argv[++i];
            opts.hf_token = hf_token_storage.c_str();
        } else if (arg == "--hf-endpoint" && i + 1 < argc) {
            hf_endpoint_storage = argv[++i];
            opts.hf_endpoint = hf_endpoint_storage.c_str();
        } else if (arg == "--limit-tensors" && i + 1 < argc) {
            limit_tensors = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Unknown option: " << arg << "\n";
            return 1;
        } else if (target.empty()) {
            target = std::string(arg);
        } else {
            std::cerr << "Unexpected positional argument: " << arg << "\n";
            return 1;
        }
    }

    if (target.empty()) {
        std::cerr << "Error: missing model path or Hugging Face repo ID.\n";
        return 1;
    }

    mv_context_t* ctx = nullptr;
    if (mv_context_create(&ctx) != MV_STATUS_OK || ctx == nullptr) {
        std::cerr << "Fatal: failed to create modelviz context.\n";
        return 2;
    }

    mv_model_t* model = nullptr;
    const bool use_hf = force_hf || looks_like_hf_target(target);
    const mv_status_code_t st = use_hf
                                    ? mv_open_hf_repo(ctx, target.c_str(), &opts, &model)
                                    : mv_open_path(ctx, target.c_str(), &opts, &model);

    if (st != MV_STATUS_OK || model == nullptr) {
        std::cerr << "Error [" << mv_status_string(st)
                  << "]: " << mv_context_last_error_message(ctx) << "\n";
        mv_context_destroy(ctx);
        return 2;
    }

    const char* rules_dir_cstr = rules_dir.empty() ? nullptr : rules_dir.c_str();

    if (output_graph) {
        char* graph_str = nullptr;
        size_t graph_len = 0;
        const mv_status_code_t gst = mv_model_reconstruct_graph_json(
            model, rules_dir_cstr, pretty_json, &graph_str, &graph_len
        );
        if (gst != MV_STATUS_OK || graph_str == nullptr) {
            std::cerr << "Error reconstructing graph: " << mv_status_string(gst) << "\n";
            mv_model_destroy(model);
            mv_context_destroy(ctx);
            return 2;
        }
        std::cout.write(graph_str, static_cast<std::streamsize>(graph_len));
        std::cout << "\n";
        mv_string_free(graph_str);
    } else if (output_json) {
        char* json_str = nullptr;
        size_t json_len = 0;
        const mv_status_code_t jst = mv_model_to_json(model, pretty_json, &json_str, &json_len);
        if (jst != MV_STATUS_OK || json_str == nullptr) {
            std::cerr << "Error serializing JSON: " << mv_status_string(jst) << "\n";
            mv_model_destroy(model);
            mv_context_destroy(ctx);
            return 2;
        }
        std::cout.write(json_str, static_cast<std::streamsize>(json_len));
        std::cout << "\n";
        mv_string_free(json_str);
    } else {
        mv_model_summary_t sum{};
        mv_model_get_summary(model, &sum);

        std::cout << "====================================================================\n";
        std::cout << " Model Inspection Summary\n";
        std::cout << "====================================================================\n";
        std::cout << " Source            : " << sum.source_label << "\n";
        std::cout << " Format            : " << format_label(sum.format)
                  << " (v" << sum.format_version << ")\n";
        std::cout << " Model Name        : "
                  << (sum.model_name[0] != '\0' ? sum.model_name : "(unspecified)") << "\n";
        std::cout << " Architecture      : "
                  << (sum.architecture[0] != '\0' ? sum.architecture : "(unspecified)") << "\n";
        std::cout << " Shards            : " << sum.shard_count << "\n";
        std::cout << " Tensors           : " << sum.tensor_count << "\n";
        std::cout << " Metadata KVs      : " << sum.metadata_kv_count << "\n";
        std::cout << " Total Parameters  : " << format_params(sum.total_parameters)
                  << " (" << sum.total_parameters << ")\n";
        std::cout << " Weight Footprint  : " << format_bytes(sum.total_weight_bytes)
                  << " (" << sum.total_weight_bytes << " bytes)\n";
        std::cout << " Header Parsed     : " << format_bytes(sum.header_bytes_parsed) << "\n";
        if (sum.network_requests > 0) {
            std::cout << " Network Traffic   : " << format_bytes(sum.network_bytes_fetched)
                      << " across " << sum.network_requests << " HTTPS requests\n";
        }
        if (sum.has_config_json) {
            std::cout << " config.json       : loaded"
                      << (sum.config_had_nonstandard_json
                              ? " (sanitized non-standard Infinity/NaN tokens)"
                              : " (strict RFC 8259)")
                      << "\n";
        }
        std::cout << "--------------------------------------------------------------------\n";

        const uint64_t show_n =
            limit_tensors < sum.tensor_count ? limit_tensors : sum.tensor_count;
        std::cout << " Tensors (showing " << show_n << " of " << sum.tensor_count << "):\n";
        for (uint64_t i = 0; i < show_n; ++i) {
            mv_tensor_view_t tv{};
            if (mv_model_get_tensor(model, i, &tv) == MV_STATUS_OK) {
                std::ostringstream shape_ss;
                shape_ss << "[";
                for (uint32_t d = 0; d < tv.n_dims; ++d) {
                    if (d > 0) shape_ss << ", ";
                    shape_ss << tv.dims[d];
                }
                shape_ss << "]";
                std::cout << "  - " << std::left << std::setw(42) << tv.name
                          << " " << std::setw(8) << tv.dtype
                          << " " << std::setw(18) << shape_ss.str()
                          << " " << format_bytes(tv.byte_size) << "\n";
            }
        }
        if (show_n < sum.tensor_count) {
            std::cout << "  ... (" << (sum.tensor_count - show_n)
                      << " more tensors; use --limit-tensors or --json)\n";
        }
        if (ctx_tokens > 0) {
            mv_memory_request_t mreq;
            mv_memory_request_init(&mreq);
            mreq.context_length = ctx_tokens;
            mreq.batch_size = batch_size > 0 ? batch_size : 1;
            mreq.kv_cache_dtype = kv_dtype.c_str();

            mv_memory_estimate_t mest{};
            if (mv_model_estimate_memory(model, rules_dir_cstr, &mreq, &mest) == MV_STATUS_OK) {
                std::cout << "--------------------------------------------------------------------\n";
                std::cout << " Runtime Memory & State Estimate (ctx=" << mest.context_length
                          << ", batch=" << mest.batch_size << ", kv=" << kv_dtype << ")\n";
                std::cout << " Static Weights    : " << format_bytes(mest.static_weight_bytes) << "\n";
                std::cout << " KV-Cache VRAM     : " << format_bytes(mest.kv_cache_bytes)
                          << " (" << mest.attention_layers_counted << " attn layers"
                          << (mest.uses_mla_kv_compression ? ", MLA compressed" : "") << ")\n";
                std::cout << " Recurrent State   : " << format_bytes(mest.recurrent_state_bytes)
                          << " (SSM=" << format_bytes(mest.ssm_state_bytes)
                          << ", Conv=" << format_bytes(mest.conv_state_bytes)
                          << ", DeltaNet=" << format_bytes(mest.deltanet_state_bytes) << ")\n";
                std::cout << " Total Est. VRAM   : " << format_bytes(mest.total_vram_bytes) << "\n";
            }
        }
        std::cout << "====================================================================\n";
    }

    mv_model_destroy(model);
    mv_context_destroy(ctx);
    return 0;
}
