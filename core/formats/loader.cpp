// SPDX-License-Identifier: AGPL-3.0-or-later

#include "formats/loader.hpp"
#include "common/endian.hpp"
#include "formats/gguf_parser.hpp"
#include "formats/safetensors_parser.hpp"
#include "json/json_sanitized.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace mv::formats {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

SiblingFileOpener make_dir_opener(
    std::string base_dir_utf8,
    platform::FileBackendPreference backend
) {
    return [base_dir = std::move(base_dir_utf8), backend](
               std::string_view rel_name
           ) -> Result<std::unique_ptr<platform::RandomAccessSource>> {
        auto joined_res = platform::join_utf8_sibling_path(base_dir, rel_name);
        if (!joined_res) {
            return joined_res.status();
        }
        return platform::open_file_utf8(joined_res.value(), backend);
    };
}

platform::FileBackendPreference to_backend_pref(mv_file_backend_t b) noexcept {
    switch (b) {
        case MV_FILE_BACKEND_MMAP: return platform::FileBackendPreference::Mmap;
        case MV_FILE_BACKEND_STDIO: return platform::FileBackendPreference::Stdio;
        default: return platform::FileBackendPreference::Auto;
    }
}

bool looks_like_safetensors_header(platform::RandomAccessSource& src) {
    if (src.size() < 10) {
        return false;
    }
    auto prefix = src.map_slice(0, 9);
    if (!prefix) {
        return false;
    }
    const uint64_t n = read_u64_le(prefix.value().data());
    if (n == 0 || n > kMaxSafeTensorsHeaderBytes) {
        return false;
    }
    // SafeTensors JSON header begins with '{' (or whitespace preceding '{')
    const auto b8 = static_cast<unsigned char>(prefix.value()[8]);
    return b8 == '{' || b8 == ' ' || b8 == '\n' || b8 == '\r' || b8 == '\t';
}

bool is_diffusers_weight_component(std::string_view key) noexcept {
    return key == "transformer" || key == "transformer_2" || key == "unet" ||
           key == "vae" || key == "text_encoder" || key == "text_encoder_2" ||
           key == "text_encoder_3" || key == "prior" || key == "controlnet" ||
           key == "image_encoder";
}

Result<ModelIR> open_local_diffusers_pipeline(
    std::string_view root_dir_utf8,
    std::string_view model_index_path,
    platform::FileBackendPreference backend
) {
    auto idx_src_res = platform::open_file_utf8(model_index_path, backend);
    if (!idx_src_res) {
        return idx_src_res.status();
    }
    auto& idx_src = *idx_src_res.value();
    if (idx_src.size() == 0 || idx_src.size() > 8ULL * 1024ULL * 1024ULL) {
        return Status::error(StatusCode::CorruptHeader, "Invalid Diffusers model_index.json size");
    }
    auto span_res = idx_src.map_slice(0, static_cast<size_t>(idx_src.size()));
    if (!span_res) {
        return span_res.status();
    }
    const std::string_view sv(
        reinterpret_cast<const char*>(span_res.value().data()),
        span_res.value().size()
    );
    auto doc_res = json::parse_lenient_json(sv);
    if (!doc_res) {
        return doc_res.status();
    }
    yyjson_val* root = doc_res.value().root();
    if (root == nullptr || !yyjson_is_obj(root)) {
        return Status::error(StatusCode::CorruptHeader, "model_index.json root must be an object");
    }

    ModelIR combined;
    combined.format = MV_FORMAT_SAFETENSORS_SHARDED;
    combined.format_version = 1;
    combined.source_label = std::string(root_dir_utf8);
    combined.io_backend = std::string(idx_src.backend_name());
    combined.header_bytes_parsed = idx_src.size();

    if (auto cls = json::get_str(yyjson_obj_get(root, "_class_name")); cls && !cls->empty()) {
        combined.architecture = std::string(*cls);
        combined.model_name = std::string(*cls);
        combined.metadata.push_back(MetadataEntry{"diffusers._class_name", std::string(*cls)});
    }

    // Collect component directories listed in model_index.json
    std::vector<std::string> components;
    size_t i = 0, n = 0;
    yyjson_val* k = nullptr;
    yyjson_val* v = nullptr;
    yyjson_obj_foreach(root, i, n, k, v) {
        const std::string_view key(yyjson_get_str(k), yyjson_get_len(k));
        if (key.starts_with("_") || !is_diffusers_weight_component(key)) {
            continue;
        }
        if (yyjson_is_arr(v) && yyjson_arr_size(v) >= 2) {
            if (auto comp_cls = json::get_str(yyjson_arr_get(v, 1))) {
                combined.metadata.push_back(MetadataEntry{
                    "diffusers." + std::string(key) + ".class", std::string(*comp_cls)
                });
            }
            components.emplace_back(key);
        }
    }

    size_t loaded_components = 0;
    for (const auto& comp : components) {
        auto comp_dir_res = platform::join_utf8_sibling_path(root_dir_utf8, comp);
        if (!comp_dir_res ||
            platform::probe_utf8_path(comp_dir_res.value()) != platform::PathKind::Directory) {
            continue;
        }
        const std::string& comp_dir = comp_dir_res.value();
        const auto opener = make_dir_opener(comp_dir, backend);

        // Probe standard Diffusers and Transformers weight entrypoints in this component folder
        Result<ModelIR> comp_res = Status::error(StatusCode::NotFound, "No weights in component");
        const char* idx_candidates[] = {
            "diffusion_pytorch_model.safetensors.index.json",
            "model.safetensors.index.json"
        };
        const char* single_candidates[] = {
            "diffusion_pytorch_model.safetensors",
            "model.safetensors"
        };

        for (const char* cand : idx_candidates) {
            auto p = platform::join_utf8_sibling_path(comp_dir, cand);
            if (p && platform::probe_utf8_path(p.value()) == platform::PathKind::RegularFile) {
                auto s = platform::open_file_utf8(p.value(), backend);
                if (s) {
                    comp_res = parse_safetensors_sharded_index(*s.value(), opener);
                    break;
                }
            }
        }
        if (!comp_res) {
            for (const char* cand : single_candidates) {
                auto p = platform::join_utf8_sibling_path(comp_dir, cand);
                if (p && platform::probe_utf8_path(p.value()) == platform::PathKind::RegularFile) {
                    auto s = platform::open_file_utf8(p.value(), backend);
                    if (s) {
                        comp_res = parse_safetensors_single(*s.value(), opener);
                        break;
                    }
                }
            }
        }
        if (!comp_res) {
            continue;
        }

        ++loaded_components;
        auto& sub = comp_res.value();
        combined.header_bytes_parsed += sub.header_bytes_parsed;

        // Attach primary denoiser config.json (transformer or unet) to combined model
        if ((comp == "transformer" || comp == "unet") && sub.has_config_json &&
            !combined.has_config_json) {
            combined.has_config_json = true;
            combined.config_had_nonstandard_json = sub.config_had_nonstandard_json;
            combined.config_nonstandard_token_count = sub.config_nonstandard_token_count;
            combined.sanitized_config_json = sub.sanitized_config_json;
            if (!sub.architecture.empty()) {
                combined.architecture = sub.architecture;
            }
        }

        for (auto& s : sub.shards) {
            s.name = comp + "/" + s.name;
            combined.shards.push_back(std::move(s));
        }
        for (auto& t : sub.tensors) {
            t.name = comp + "." + t.name;
            t.shard_name = comp + "/" + t.shard_name;
            combined.tensors.push_back(std::move(t));
        }
    }

    if (loaded_components == 0) {
        return Status::error(
            StatusCode::NotFound,
            "Diffusers model_index.json found, but no .safetensors components were located under: " +
                std::string(root_dir_utf8)
        );
    }

    combined.metadata_kv_count = combined.metadata.size();
    combined.finalize_aggregates();
    return combined;
}

} // namespace

Result<ModelIR> open_random_access_source(
    platform::RandomAccessSource& source,
    const ParseOptions& options
) {
    const std::string hint = to_lower_ascii(options.format_hint);
    if (hint == "gguf") {
        return parse_gguf(source, options);
    }
    if (hint == "safetensors") {
        return parse_safetensors_single(source);
    }

    if (source.size() >= 4) {
        auto magic_res = source.map_slice(0, 4);
        if (!magic_res) {
            return magic_res.status();
        }
        if (has_gguf_magic(magic_res.value())) {
            return parse_gguf(source, options);
        }
    }

    if (looks_like_safetensors_header(source)) {
        return parse_safetensors_single(source);
    }

    const std::string lower_label = to_lower_ascii(source.source_label());
    if (lower_label.ends_with(".gguf")) {
        return parse_gguf(source, options);
    }
    if (lower_label.ends_with(".safetensors")) {
        return parse_safetensors_single(source);
    }

    return Status::error(
        StatusCode::UnsupportedFormat,
        "Unsupported model format (strictly .gguf and .safetensors are supported): " +
            std::string(source.source_label())
    );
}

Result<ModelIR> open_local_path(
    std::string_view utf8_path,
    const ParseOptions& options
) {
    if (utf8_path.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty path");
    }

    const auto backend = to_backend_pref(options.file_backend);
    const auto kind = platform::probe_utf8_path(utf8_path);

    if (kind == platform::PathKind::NotFound) {
        return Status::error(
            StatusCode::NotFound,
            "Path does not exist: " + std::string(utf8_path)
        );
    }

    if (kind == platform::PathKind::Directory) {
        const auto opener = make_dir_opener(std::string(utf8_path), backend);

        // 0. Check for Diffusers multi-component pipeline (`model_index.json`)
        auto diffusers_idx = platform::join_utf8_sibling_path(utf8_path, "model_index.json");
        if (diffusers_idx &&
            platform::probe_utf8_path(diffusers_idx.value()) == platform::PathKind::RegularFile) {
            return open_local_diffusers_pipeline(utf8_path, diffusers_idx.value(), backend);
        }

        // Prefer sharded `model.safetensors.index.json`, then single `model.safetensors`
        auto idx_path_res = platform::join_utf8_sibling_path(
            utf8_path, "model.safetensors.index.json"
        );
        if (idx_path_res &&
            platform::probe_utf8_path(idx_path_res.value()) == platform::PathKind::RegularFile) {
            auto idx_src_res = platform::open_file_utf8(idx_path_res.value(), backend);
            if (!idx_src_res) {
                return idx_src_res.status();
            }
            return parse_safetensors_sharded_index(*idx_src_res.value(), opener);
        }

        auto single_path_res = platform::join_utf8_sibling_path(utf8_path, "model.safetensors");
        if (single_path_res &&
            platform::probe_utf8_path(single_path_res.value()) == platform::PathKind::RegularFile) {
            auto single_src_res = platform::open_file_utf8(single_path_res.value(), backend);
            if (!single_src_res) {
                return single_src_res.status();
            }
            return parse_safetensors_single(*single_src_res.value(), opener);
        }

        // Fallback: probe directory for a unique *.safetensors.index.json or single *.safetensors
        auto entries_res = platform::list_utf8_dir_regular_files(utf8_path);
        if (entries_res) {
            std::vector<std::string> index_files;
            std::vector<std::string> st_files;
            for (const auto& name : entries_res.value()) {
                const std::string lower = to_lower_ascii(name);
                if (lower.ends_with(".safetensors.index.json")) {
                    index_files.push_back(name);
                } else if (lower.ends_with(".safetensors")) {
                    st_files.push_back(name);
                }
            }
            if (index_files.size() == 1) {
                auto p = platform::join_utf8_sibling_path(utf8_path, index_files[0]);
                if (p) {
                    auto src = platform::open_file_utf8(p.value(), backend);
                    if (!src) return src.status();
                    return parse_safetensors_sharded_index(*src.value(), opener);
                }
            }
            if (st_files.size() == 1) {
                auto p = platform::join_utf8_sibling_path(utf8_path, st_files[0]);
                if (p) {
                    auto src = platform::open_file_utf8(p.value(), backend);
                    if (!src) return src.status();
                    return parse_safetensors_single(*src.value(), opener);
                }
            }
        }

        return Status::error(
            StatusCode::NotFound,
            "Directory does not contain a recognized SafeTensors index or single .safetensors file: " +
                std::string(utf8_path)
        );
    }

    const std::string lower_path = to_lower_ascii(utf8_path);
    auto file_src_res = platform::open_file_utf8(utf8_path, backend);
    if (!file_src_res) {
        return file_src_res.status();
    }
    auto& file_src = *file_src_res.value();

    const std::string parent_dir = platform::parent_utf8_dir(utf8_path);
    const auto opener = make_dir_opener(parent_dir, backend);

    if (lower_path.ends_with("model_index.json")) {
        return open_local_diffusers_pipeline(parent_dir, utf8_path, backend);
    }
    if (lower_path.ends_with(".safetensors.index.json")) {
        return parse_safetensors_sharded_index(file_src, opener);
    }
    if (lower_path.ends_with(".gguf")) {
        return parse_gguf(file_src, options);
    }
    if (lower_path.ends_with(".safetensors")) {
        return parse_safetensors_single(file_src, opener);
    }

    // Fallback to magic-byte inspection (e.g. extensionless blobs)
    if (file_src.size() >= 4) {
        auto magic_res = file_src.map_slice(0, 4);
        if (magic_res && has_gguf_magic(magic_res.value())) {
            return parse_gguf(file_src, options);
        }
    }
    if (looks_like_safetensors_header(file_src)) {
        return parse_safetensors_single(file_src, opener);
    }

    return Status::error(
        StatusCode::UnsupportedFormat,
        "Unsupported file format (expected .gguf, .safetensors, or model.safetensors.index.json): " +
            std::string(utf8_path)
    );
}

} // namespace mv::formats
