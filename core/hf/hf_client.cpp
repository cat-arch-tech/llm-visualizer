// SPDX-License-Identifier: AGPL-3.0-or-later

#include "hf/hf_client.hpp"
#include "common/endian.hpp"
#include "formats/safetensors_parser.hpp"
#include "json/json_sanitized.hpp"

#include <charconv>
#include <set>
#include <string>
#include <vector>

namespace mv::hf {

namespace {

std::string trim_slashes(std::string_view s) {
    while (!s.empty() && s.front() == '/') {
        s.remove_prefix(1);
    }
    while (!s.empty() && s.back() == '/') {
        s.remove_suffix(1);
    }
    return std::string(s);
}

bool validate_safe_rel_path(std::string_view rel) noexcept {
    if (rel.empty() || rel.front() == '/' ||
        rel.find('\\') != std::string_view::npos ||
        rel.find(':') != std::string_view::npos) {
        return false;
    }
    size_t pos = 0;
    while (pos <= rel.size()) {
        const size_t next = rel.find('/', pos);
        const std::string_view seg =
            (next == std::string_view::npos) ? rel.substr(pos) : rel.substr(pos, next - pos);
        if (seg == "..") {
            return false;
        }
        if (next == std::string_view::npos) {
            break;
        }
        pos = next + 1;
    }
    return true;
}

std::string url_encode_path_segments(std::string_view path) {
    std::string out;
    out.reserve(path.size());
    constexpr char kHex[] = "0123456789ABCDEF";
    for (unsigned char c : path) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' ||
            c == '.' || c == '~' || c == '/') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0F]);
            out.push_back(kHex[c & 0x0F]);
        }
    }
    return out;
}

std::string build_resolve_url(const HfRepoRef& ref, std::string_view file_path) {
    std::string base = ref.endpoint;
    while (!base.empty() && base.back() == '/') {
        base.pop_back();
    }
    return base + "/" + ref.repo_id + "/resolve/" +
           url_encode_path_segments(ref.revision) + "/" +
           url_encode_path_segments(file_path);
}

// Parse total file size from `Content-Range: bytes 0-7/14969512456` if present.
std::optional<uint64_t> parse_content_range_total(const platform::HttpResponse& resp) noexcept {
    const auto cr = resp.header("Content-Range");
    if (!cr) {
        return std::nullopt;
    }
    const size_t slash = cr->rfind('/');
    if (slash == std::string_view::npos || slash + 1 >= cr->size()) {
        return std::nullopt;
    }
    const std::string_view total_sv = cr->substr(slash + 1);
    if (total_sv == "*") {
        return std::nullopt;
    }
    uint64_t val = 0;
    const auto [ptr, ec] = std::from_chars(
        total_sv.data(), total_sv.data() + total_sv.size(), val
    );
    if (ec == std::errc{} && ptr == total_sv.data() + total_sv.size()) {
        return val;
    }
    return std::nullopt;
}

Status make_http_status_error(std::string_view url, int code) {
    if (code == 401 || code == 403) {
        return Status::error(
            StatusCode::HttpError,
            "HTTP " + std::to_string(code) + " accessing '" + std::string(url) +
                "' (repository may be gated/private; supply HF_TOKEN or --hf-token)"
        );
    }
    if (code == 404) {
        return Status::error(
            StatusCode::NotFound,
            "HTTP 404 Not Found: '" + std::string(url) + "'"
        );
    }
    return Status::error(
        StatusCode::HttpError,
        "HTTP " + std::to_string(code) + " accessing '" + std::string(url) + "'"
    );
}

Status fetch_remote_shard_header(
    platform::HttpRangeClient& http,
    const HfRepoRef& ref,
    std::string_view shard_filename,
    const std::vector<platform::HttpHeader>& auth_headers,
    ModelIR& model,
    std::string_view tensor_prefix = {}
) {
    if (!validate_safe_rel_path(shard_filename)) {
        return Status::error(
            StatusCode::CorruptHeader,
            "Unsafe remote shard path rejected: " + std::string(shard_filename)
        );
    }

    const std::string shard_url = build_resolve_url(ref, shard_filename);

    // Step A: Range: bytes=0-7 to read little-endian uint64 header byte length N
    auto len_resp_res = http.get_range(shard_url, 0, 7, auth_headers, 8);
    if (!len_resp_res) {
        return len_resp_res.status();
    }
    const auto& len_resp = len_resp_res.value();
    ++model.network_requests;
    model.network_bytes_fetched += len_resp.body.size();

    if (len_resp.status_code != 206) {
        if (len_resp.status_code == 200) {
            return Status::error(
                StatusCode::HttpError,
                "Server returned HTTP 200 instead of 206 Partial Content for Range request on '" +
                    shard_url + "'"
            );
        }
        return make_http_status_error(shard_url, len_resp.status_code);
    }
    if (len_resp.body.size() < 8) {
        return Status::error(
            StatusCode::CorruptHeader,
            "Remote SafeTensors shard '" + std::string(shard_filename) +
                "' returned fewer than 8 bytes on Range 0-7"
        );
    }

    const uint64_t header_len = read_u64_le(len_resp.body.data());
    if (header_len == 0 || header_len > formats::kMaxSafeTensorsHeaderBytes) {
        return Status::error(
            StatusCode::CorruptHeader,
            "Invalid remote SafeTensors header size N=" + std::to_string(header_len) +
                " in '" + std::string(shard_filename) + "'"
        );
    }

    const auto total_shard_bytes = parse_content_range_total(len_resp);

    // Step B: Range: bytes=8-{8+N-1} to fetch ONLY the JSON tensor header
    const uint64_t end_inclusive = 8ULL + header_len - 1ULL;
    auto hdr_resp_res = http.get_range(shard_url, 8, end_inclusive, auth_headers, header_len);
    if (!hdr_resp_res) {
        return hdr_resp_res.status();
    }
    const auto& hdr_resp = hdr_resp_res.value();
    ++model.network_requests;
    model.network_bytes_fetched += hdr_resp.body.size();

    if (hdr_resp.status_code != 206) {
        if (hdr_resp.status_code == 200) {
            return Status::error(
                StatusCode::HttpError,
                "Server returned HTTP 200 instead of 206 Partial Content for header Range on '" +
                    shard_url + "'"
            );
        }
        return make_http_status_error(shard_url, hdr_resp.status_code);
    }
    if (hdr_resp.body.size() < header_len) {
        return Status::error(
            StatusCode::CorruptHeader,
            "Short HTTP Range body for header of '" + std::string(shard_filename) +
                "' (expected " + std::to_string(header_len) + ", got " +
                std::to_string(hdr_resp.body.size()) + ")"
        );
    }

    const size_t before_count = model.tensors.size();
    const std::string_view json_sv(
        reinterpret_cast<const char*>(hdr_resp.body.data()),
        static_cast<size_t>(header_len)
    );
    auto st = formats::parse_safetensors_header_json(
        json_sv,
        shard_filename,
        header_len,
        total_shard_bytes,
        model
    );
    if (st && !tensor_prefix.empty()) {
        for (size_t i = before_count; i < model.tensors.size(); ++i) {
            model.tensors[i].name = std::string(tensor_prefix) + "." + model.tensors[i].name;
        }
    }
    return st;
}

bool is_remote_diffusers_component(std::string_view key) noexcept {
    return key == "transformer" || key == "transformer_2" || key == "unet" ||
           key == "vae" || key == "text_encoder" || key == "text_encoder_2" ||
           key == "text_encoder_3" || key == "prior" || key == "controlnet" ||
           key == "image_encoder";
}

Status inspect_remote_diffusers_pipeline(
    platform::HttpRangeClient& http,
    const HfRepoRef& ref,
    std::string_view model_index_json,
    const std::vector<platform::HttpHeader>& headers,
    ModelIR& model
) {
    auto doc_res = json::parse_lenient_json(model_index_json);
    if (!doc_res) {
        return doc_res.status();
    }
    yyjson_val* root = doc_res.value().root();
    if (root == nullptr || !yyjson_is_obj(root)) {
        return Status::error(StatusCode::CorruptHeader, "Remote model_index.json root is not object");
    }
    if (auto cls = json::get_str(yyjson_obj_get(root, "_class_name")); cls && !cls->empty()) {
        model.architecture = std::string(*cls);
        model.metadata.push_back(MetadataEntry{"diffusers._class_name", std::string(*cls)});
    }

    std::vector<std::string> components;
    size_t i = 0, n = 0;
    yyjson_val* k = nullptr;
    yyjson_val* v = nullptr;
    yyjson_obj_foreach(root, i, n, k, v) {
        const std::string_view key(yyjson_get_str(k), yyjson_get_len(k));
        if (!key.starts_with("_") && is_remote_diffusers_component(key) && yyjson_is_arr(v)) {
            if (auto comp_cls = json::get_str(yyjson_arr_get(v, 1))) {
                model.metadata.push_back(MetadataEntry{
                    "diffusers." + std::string(key) + ".class", std::string(*comp_cls)
                });
            }
            components.emplace_back(key);
        }
    }

    size_t loaded_comps = 0;
    for (const auto& comp : components) {
        // Fetch primary denoiser config.json (transformer or unet)
        if ((comp == "transformer" || comp == "unet") && !model.has_config_json) {
            const std::string cfg_url = build_resolve_url(ref, comp + "/config.json");
            auto cfg_r = http.get(cfg_url, headers, 16ULL * 1024ULL * 1024ULL);
            if (cfg_r && cfg_r.value().status_code == 200) {
                ++model.network_requests;
                model.network_bytes_fetched += cfg_r.value().body.size();
                const std::string_view sv(
                    reinterpret_cast<const char*>(cfg_r.value().body.data()),
                    cfg_r.value().body.size()
                );
                (void)formats::attach_config_json(sv, model);
            }
        }

        // Probe sharded index first, then single-file weights in component subdirectory
        bool comp_ok = false;
        for (const char* idx_name : {"diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"}) {
            const std::string idx_url = build_resolve_url(ref, comp + "/" + idx_name);
            auto idx_r = http.get(idx_url, headers, 64ULL * 1024ULL * 1024ULL);
            if (!idx_r) continue;
            ++model.network_requests;
            model.network_bytes_fetched += idx_r.value().body.size();
            if (idx_r.value().status_code != 200) continue;

            const std::string_view sv(
                reinterpret_cast<const char*>(idx_r.value().body.data()),
                idx_r.value().body.size()
            );
            auto idoc = json::parse_strict_json(sv);
            if (!idoc) idoc = json::parse_lenient_json(sv);
            if (!idoc) return idoc.status();
            yyjson_val* wm = yyjson_obj_get(idoc.value().root(), "weight_map");
            if (wm == nullptr || !yyjson_is_obj(wm)) continue;

            std::set<std::string> shards;
            size_t wi = 0, wn = 0;
            yyjson_val* wk = nullptr;
            yyjson_val* wv = nullptr;
            yyjson_obj_foreach(wm, wi, wn, wk, wv) {
                if (auto s = json::get_str(wv); s && !s->empty()) {
                    shards.insert(std::string(*s));
                }
            }
            for (const auto& sh : shards) {
                if (auto st = fetch_remote_shard_header(
                        http, ref, comp + "/" + sh, headers, model, comp
                    );
                    !st) {
                    return st;
                }
            }
            comp_ok = !shards.empty();
            break;
        }

        if (!comp_ok) {
            for (const char* single_name : {"diffusion_pytorch_model.safetensors", "model.safetensors"}) {
                auto st = fetch_remote_shard_header(
                    http, ref, comp + "/" + single_name, headers, model, comp
                );
                if (st) {
                    comp_ok = true;
                    break;
                }
                if (st.code() != StatusCode::NotFound) {
                    return st;
                }
            }
        }
        if (comp_ok) {
            ++loaded_comps;
        }
    }

    if (loaded_comps == 0) {
        return Status::error(
            StatusCode::NotFound,
            "Remote Diffusers model_index.json contained no accessible .safetensors components"
        );
    }
    return Status::ok();
}

} // namespace

Result<HfRepoRef> parse_hf_repo_ref(
    std::string_view repo_or_url,
    std::string_view default_endpoint
) {
    if (repo_or_url.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty Hugging Face repo ID or URL");
    }

    HfRepoRef ref;
    ref.endpoint = default_endpoint.empty()
                       ? std::string("https://huggingface.co")
                       : std::string(default_endpoint);

    std::string_view rest = repo_or_url;

    // Strip query/fragment if pasted from browser
    if (const size_t q = rest.find_first_of("?#"); q != std::string_view::npos) {
        rest = rest.substr(0, q);
    }

    if (rest.starts_with("https://") || rest.starts_with("http://")) {
        const size_t scheme_end = rest.find("://") + 3;
        const size_t path_slash = rest.find('/', scheme_end);
        if (path_slash == std::string_view::npos) {
            return Status::error(
                StatusCode::InvalidArgument,
                "Hugging Face URL missing owner/repo path: " + std::string(repo_or_url)
            );
        }
        ref.endpoint = std::string(rest.substr(0, path_slash));
        rest = rest.substr(path_slash + 1);
    } else if (rest.starts_with("hf://")) {
        rest.remove_prefix(5);
    }

    std::string cleaned = trim_slashes(rest);
    if (cleaned.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty Hugging Face repository path");
    }

    // Handle optional `/tree/<revision>` or `/resolve/<revision>/...` or `/blob/<revision>/...`
    const size_t first_slash = cleaned.find('/');
    if (first_slash == std::string::npos) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Expected 'owner/repo' format for Hugging Face repo, got: " + cleaned
        );
    }
    const size_t second_slash = cleaned.find('/', first_slash + 1);
    std::string owner_repo = (second_slash == std::string::npos)
                                 ? cleaned
                                 : cleaned.substr(0, second_slash);

    if (second_slash != std::string::npos) {
        const std::string_view tail = std::string_view(cleaned).substr(second_slash + 1);
        if (tail.starts_with("tree/")) {
            // Preserve full branch name including slashes (e.g. `tree/refs/pr/4`)
            std::string_view rev_part = tail.substr(5);
            if (!rev_part.empty()) {
                ref.revision = std::string(rev_part);
            }
        } else {
            for (std::string_view marker : {"resolve/", "blob/"}) {
                if (tail.starts_with(marker)) {
                    std::string_view rev_part = tail.substr(marker.size());
                    const size_t rev_slash = rev_part.find('/');
                    if (rev_slash != std::string_view::npos) {
                        rev_part = rev_part.substr(0, rev_slash);
                    }
                    if (!rev_part.empty()) {
                        ref.revision = std::string(rev_part);
                    }
                    break;
                }
            }
        }
    }

    // Handle `@revision` suffix on `owner/repo@revision`
    if (const size_t at_pos = owner_repo.find('@'); at_pos != std::string::npos) {
        const std::string rev = owner_repo.substr(at_pos + 1);
        owner_repo.resize(at_pos);
        if (rev.empty()) {
            return Status::error(
                StatusCode::InvalidArgument,
                "Empty revision after '@' in: " + std::string(repo_or_url)
            );
        }
        ref.revision = rev;
    }

    const size_t sep = owner_repo.find('/');
    if (sep == std::string::npos || sep == 0 || sep + 1 >= owner_repo.size() ||
        owner_repo.find('/', sep + 1) != std::string::npos ||
        owner_repo.find("..") != std::string::npos) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Invalid Hugging Face 'owner/repo' identifier: " + owner_repo
        );
    }

    ref.repo_id = std::move(owner_repo);
    return ref;
}

Result<ModelIR> inspect_hf_repo(
    std::string_view repo_or_url,
    platform::HttpRangeClient& http_client,
    const ParseOptions& options
) {
    auto ref_res = parse_hf_repo_ref(repo_or_url, options.hf_endpoint);
    if (!ref_res) {
        return ref_res.status();
    }
    const HfRepoRef& ref = ref_res.value();

    std::string token = options.hf_token;
    if (token.empty()) {
        if (auto env_tok = platform::get_env_utf8("HF_TOKEN")) {
            token = *env_tok;
        }
    }

    std::vector<platform::HttpHeader> headers;
    if (!token.empty()) {
        headers.push_back(platform::HttpHeader{"Authorization", "Bearer " + token});
    }

    // RAII guard to wipe sensitive token copies from heap memory on any exit path
    struct TokenWiper {
        std::string& tok;
        std::vector<platform::HttpHeader>& hdrs;
        static void wipe(std::string& s) noexcept {
            volatile char* p = s.data();
            for (size_t i = 0; i < s.size(); ++i) {
                p[i] = '\0';
            }
            s.clear();
        }
        ~TokenWiper() noexcept {
            wipe(tok);
            for (auto& h : hdrs) {
                wipe(h.value);
            }
        }
    } token_wiper{token, headers};

    ModelIR model;
    model.format = MV_FORMAT_HF_REMOTE_SAFETENSORS;
    model.format_version = 1;
    model.source_label = ref.repo_id + "@" + ref.revision;
    model.io_backend = "http-range";
    model.model_name = ref.repo_id;

    // 1. Fetch config.json (optional; 404 is allowed, 401/403 reported immediately)
    {
        const std::string cfg_url = build_resolve_url(ref, "config.json");
        auto cfg_resp_res = http_client.get(cfg_url, headers, 16ULL * 1024ULL * 1024ULL);
        if (!cfg_resp_res) {
            return cfg_resp_res.status();
        }
        const auto& cfg_resp = cfg_resp_res.value();
        ++model.network_requests;
        model.network_bytes_fetched += cfg_resp.body.size();

        if (cfg_resp.status_code == 200) {
            const std::string_view sv(
                reinterpret_cast<const char*>(cfg_resp.body.data()),
                cfg_resp.body.size()
            );
            if (auto st = formats::attach_config_json(sv, model); !st) {
                return st;
            }
        } else if (cfg_resp.status_code == 401 || cfg_resp.status_code == 403) {
            return make_http_status_error(cfg_url, cfg_resp.status_code);
        }
    }

    // 2. Probe model.safetensors.index.json (sharded) first
    const std::string index_url = build_resolve_url(ref, "model.safetensors.index.json");
    auto idx_resp_res = http_client.get(index_url, headers, 64ULL * 1024ULL * 1024ULL);
    if (!idx_resp_res) {
        return idx_resp_res.status();
    }
    const auto& idx_resp = idx_resp_res.value();
    ++model.network_requests;
    model.network_bytes_fetched += idx_resp.body.size();

    if (idx_resp.status_code == 200) {
        const std::string_view idx_sv(
            reinterpret_cast<const char*>(idx_resp.body.data()),
            idx_resp.body.size()
        );
        auto doc_res = json::parse_lenient_json(idx_sv);
        if (!doc_res) {
            return doc_res.status();
        }
        yyjson_val* root = doc_res.value().root();
        yyjson_val* weight_map = (root != nullptr && yyjson_is_obj(root))
                                     ? yyjson_obj_get(root, "weight_map")
                                     : nullptr;
        if (weight_map == nullptr || !yyjson_is_obj(weight_map)) {
            return Status::error(
                StatusCode::CorruptHeader,
                "Remote model.safetensors.index.json missing weight_map"
            );
        }

        std::set<std::string> unique_shards;
        size_t i = 0;
        size_t n = 0;
        yyjson_val* k = nullptr;
        yyjson_val* v = nullptr;
        yyjson_obj_foreach(weight_map, i, n, k, v) {
            const auto s = json::get_str(v);
            if (!s || s->empty()) {
                return Status::error(StatusCode::CorruptHeader, "Invalid shard name in weight_map");
            }
            unique_shards.insert(std::string(*s));
        }
        if (unique_shards.empty()) {
            return Status::error(StatusCode::CorruptHeader, "Empty remote weight_map");
        }

        for (const auto& shard : unique_shards) {
            if (auto st = fetch_remote_shard_header(http_client, ref, shard, headers, model); !st) {
                return st;
            }
        }
    } else if (idx_resp.status_code == 404) {
        // 3. Fallback to single-file `model.safetensors`, or Diffusers `model_index.json` pipeline
        auto single_st = fetch_remote_shard_header(
            http_client, ref, "model.safetensors", headers, model
        );
        if (!single_st) {
            if (single_st.code() == StatusCode::NotFound) {
                const std::string mi_url = build_resolve_url(ref, "model_index.json");
                auto mi_res = http_client.get(mi_url, headers, 8ULL * 1024ULL * 1024ULL);
                if (mi_res && mi_res.value().status_code == 200) {
                    ++model.network_requests;
                    model.network_bytes_fetched += mi_res.value().body.size();
                    const std::string_view mi_sv(
                        reinterpret_cast<const char*>(mi_res.value().body.data()),
                        mi_res.value().body.size()
                    );
                    if (auto dst = inspect_remote_diffusers_pipeline(
                            http_client, ref, mi_sv, headers, model
                        );
                        !dst) {
                        return dst;
                    }
                } else {
                    return single_st;
                }
            } else {
                return single_st;
            }
        }
    } else {
        return make_http_status_error(index_url, idx_resp.status_code);
    }

    model.metadata_kv_count = model.metadata.size();
    model.finalize_aggregates();
    return model;
}

} // namespace mv::hf
