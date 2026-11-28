// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "hf/hf_client.hpp"
#include "platform/http_client.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct RecordedRequest {
    std::string url;
    bool is_range = false;
    uint64_t start = 0;
    uint64_t end = 0;
    std::string auth_header;
};

// Deterministic in-memory mock HttpRangeClient holding multi-GB virtual shard files where
// only the header bytes exist in memory (proving weights are never requested!).
class MockHfHttpClient final : public mv::platform::HttpRangeClient {
public:
    struct VirtualFile {
        std::vector<std::byte> prefix_bytes;
        uint64_t simulated_total_size = 0;
    };

    void add_json_file(std::string url, std::string_view text) {
        VirtualFile vf;
        vf.prefix_bytes.reserve(text.size());
        for (char c : text) vf.prefix_bytes.push_back(static_cast<std::byte>(c));
        vf.simulated_total_size = vf.prefix_bytes.size();
        files_[std::move(url)] = std::move(vf);
    }

    void add_virtual_safetensors_shard(
        std::string url,
        std::string_view header_json,
        uint64_t simulated_multi_gb_size
    ) {
        VirtualFile vf;
        const uint64_t n = header_json.size();
        for (int i = 0; i < 8; ++i) {
            vf.prefix_bytes.push_back(static_cast<std::byte>((n >> (8 * i)) & 0xFF));
        }
        for (char c : header_json) {
            vf.prefix_bytes.push_back(static_cast<std::byte>(c));
        }
        vf.simulated_total_size = simulated_multi_gb_size;
        files_[std::move(url)] = std::move(vf);
    }

    mv::Result<mv::platform::HttpResponse> get(
        std::string_view url,
        const std::vector<mv::platform::HttpHeader>& headers,
        uint64_t /*max_response_bytes*/
    ) override {
        RecordedRequest rec;
        rec.url = std::string(url);
        rec.is_range = false;
        for (const auto& h : headers) {
            if (h.name == "Authorization") rec.auth_header = h.value;
        }
        requests.push_back(rec);

        const auto it = files_.find(std::string(url));
        mv::platform::HttpResponse resp;
        if (it == files_.end()) {
            resp.status_code = 404;
            return resp;
        }
        resp.status_code = 200;
        resp.body = it->second.prefix_bytes;
        return resp;
    }

    mv::Result<mv::platform::HttpResponse> get_range(
        std::string_view url,
        uint64_t start_byte,
        uint64_t end_byte_inclusive,
        const std::vector<mv::platform::HttpHeader>& headers,
        uint64_t /*max_response_bytes*/
    ) override {
        RecordedRequest rec;
        rec.url = std::string(url);
        rec.is_range = true;
        rec.start = start_byte;
        rec.end = end_byte_inclusive;
        for (const auto& h : headers) {
            if (h.name == "Authorization") rec.auth_header = h.value;
        }
        requests.push_back(rec);

        const auto it = files_.find(std::string(url));
        mv::platform::HttpResponse resp;
        if (it == files_.end()) {
            resp.status_code = 404;
            return resp;
        }

        // Fail immediately if code ever tries to read past the header into weight payloads!
        if (end_byte_inclusive >= it->second.prefix_bytes.size()) {
            return mv::Status::error(
                mv::StatusCode::OutOfRange,
                "MockHfHttpClient: attempted to fetch tensor weight payload bytes!"
            );
        }

        resp.status_code = 206;
        resp.headers.push_back(mv::platform::HttpHeader{
            "Content-Range",
            "bytes " + std::to_string(start_byte) + "-" +
                std::to_string(end_byte_inclusive) + "/" +
                std::to_string(it->second.simulated_total_size)
        });
        const auto begin_it =
            it->second.prefix_bytes.begin() + static_cast<std::ptrdiff_t>(start_byte);
        const auto end_it =
            it->second.prefix_bytes.begin() + static_cast<std::ptrdiff_t>(end_byte_inclusive + 1);
        resp.body.assign(begin_it, end_it);
        return resp;
    }

    std::vector<RecordedRequest> requests;

private:
    std::map<std::string, VirtualFile> files_;
};

} // namespace

MV_TEST(hf_range_client, parses_repo_urls_and_revisions) {
    auto r1 = mv::hf::parse_hf_repo_ref("Qwen/Qwen3-8B");
    MV_ASSERT_TRUE(r1.is_ok());
    MV_ASSERT_EQ(r1.value().repo_id, "Qwen/Qwen3-8B");
    MV_ASSERT_EQ(r1.value().revision, "main");

    auto r2 = mv::hf::parse_hf_repo_ref("https://huggingface.co/nvidia/Nemotron-H-8B@v1.2");
    MV_ASSERT_TRUE(r2.is_ok());
    MV_ASSERT_EQ(r2.value().repo_id, "nvidia/Nemotron-H-8B");
    MV_ASSERT_EQ(r2.value().revision, "v1.2");

    auto r3 = mv::hf::parse_hf_repo_ref("https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1/tree/refs/pr/4");
    MV_ASSERT_TRUE(r3.is_ok());
    MV_ASSERT_EQ(r3.value().repo_id, "mistralai/Mamba-Codestral-7B-v0.1");
    MV_ASSERT_EQ(r3.value().revision, "refs/pr/4");
}

MV_TEST(hf_range_client, rejects_http_200_non_range_response) {
    class NonRangeServer final : public mv::platform::HttpRangeClient {
    public:
        mv::Result<mv::platform::HttpResponse> get(
            std::string_view /*url*/,
            const std::vector<mv::platform::HttpHeader>& /*headers*/,
            uint64_t /*max_response_bytes*/
        ) override {
            mv::platform::HttpResponse r;
            r.status_code = 404;
            return r;
        }
        mv::Result<mv::platform::HttpResponse> get_range(
            std::string_view /*url*/,
            uint64_t /*start_byte*/,
            uint64_t /*end_byte_inclusive*/,
            const std::vector<mv::platform::HttpHeader>& /*headers*/,
            uint64_t /*max_response_bytes*/
        ) override {
            mv::platform::HttpResponse r;
            r.status_code = 200; // Server ignored Range header!
            r.body.resize(8, std::byte{0});
            return r;
        }
    };

    NonRangeServer srv;
    auto res = mv::hf::inspect_hf_repo("owner/repo", srv);
    MV_ASSERT_FALSE(res.is_ok());
    MV_ASSERT_EQ(res.status().code(), mv::StatusCode::HttpError);
}

MV_TEST(hf_range_client, inspects_multi_gb_sharded_repo_in_kilobytes_via_range_slicing) {
    MockHfHttpClient mock;
    const std::string base = "https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1/resolve/rev42/";

    mock.add_json_file(base + "config.json", R"({
        "model_type": "mamba2",
        "hidden_size": 4096,
        "time_step_limit": [0.0, Infinity]
    })");

    mock.add_json_file(base + "model.safetensors.index.json", R"({
        "weight_map": {
            "backbone.embeddings.weight": "model-00001-of-00002.safetensors",
            "backbone.layers.0.mixer.in_proj.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors"
        }
    })");

    // Simulate two ~4 GiB shards while storing ONLY ~250-byte JSON headers in memory!
    const std::string s1_hdr = R"({"backbone.embeddings.weight":{"dtype":"BF16","shape":[32768,4096],"data_offsets":[0,268435456]},"backbone.layers.0.mixer.in_proj.weight":{"dtype":"BF16","shape":[10240,4096],"data_offsets":[268435456,352321536]}})";
    const std::string s2_hdr = R"({"lm_head.weight":{"dtype":"BF16","shape":[32768,4096],"data_offsets":[0,268435456]}})";

    mock.add_virtual_safetensors_shard(
        base + "model-00001-of-00002.safetensors", s1_hdr, 4000000000ULL
    );
    mock.add_virtual_safetensors_shard(
        base + "model-00002-of-00002.safetensors", s2_hdr, 4000000000ULL
    );

    mv::ParseOptions opts;
    opts.hf_token = "hf_secret_unit_test_token";

    auto res = mv::hf::inspect_hf_repo(
        "mistralai/Mamba-Codestral-7B-v0.1@rev42", mock, opts
    );
    MV_ASSERT_TRUE(res.is_ok());

    const auto& ir = res.value();
    MV_ASSERT_EQ(ir.format, MV_FORMAT_HF_REMOTE_SAFETENSORS);
    MV_ASSERT_EQ(ir.architecture, "mamba2");
    MV_ASSERT_TRUE(ir.has_config_json);
    MV_ASSERT_TRUE(ir.config_had_nonstandard_json);
    MV_ASSERT_EQ(ir.shards.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(ir.shards[0].total_file_bytes, 4000000000ULL);
    MV_ASSERT_EQ(ir.tensors.size(), static_cast<size_t>(3));

    // Verify exact 6 HTTP requests:
    // 0: GET config.json
    // 1: GET model.safetensors.index.json
    // 2: Range 0-7 on shard 1
    // 3: Range 8-{8+N1-1} on shard 1
    // 4: Range 0-7 on shard 2
    // 5: Range 8-{8+N2-1} on shard 2
    MV_ASSERT_EQ(mock.requests.size(), static_cast<size_t>(6));
    MV_ASSERT_TRUE(mock.requests[2].is_range);
    MV_ASSERT_EQ(mock.requests[2].start, 0ULL);
    MV_ASSERT_EQ(mock.requests[2].end, 7ULL);
    MV_ASSERT_EQ(mock.requests[2].auth_header, "Bearer hf_secret_unit_test_token");

    MV_ASSERT_TRUE(mock.requests[3].is_range);
    MV_ASSERT_EQ(mock.requests[3].start, 8ULL);
    MV_ASSERT_EQ(mock.requests[3].end, 8ULL + s1_hdr.size() - 1ULL);

    MV_ASSERT_TRUE(mock.requests[4].is_range);
    MV_ASSERT_EQ(mock.requests[4].start, 0ULL);
    MV_ASSERT_EQ(mock.requests[4].end, 7ULL);

    MV_ASSERT_TRUE(mock.requests[5].is_range);
    MV_ASSERT_EQ(mock.requests[5].start, 8ULL);
    MV_ASSERT_EQ(mock.requests[5].end, 8ULL + s2_hdr.size() - 1ULL);

    // Total network traffic must be < 2 KiB despite inspecting ~620 MB of tensors across 8 GB shards!
    MV_ASSERT_TRUE(ir.network_bytes_fetched < 2048ULL);
}

MV_TEST(hf_range_client, inspects_remote_diffusers_model_index_pipeline_via_range) {
    MockHfHttpClient mock;
    const std::string base = "https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/";

    mock.add_json_file(base + "model_index.json", R"({
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"]
    })");
    mock.add_json_file(base + "transformer/config.json", R"({
        "model_type": "flux",
        "num_layers": 19,
        "num_single_layers": 38
    })");

    const std::string tr_hdr = R"({"x_embedder.weight":{"dtype":"BF16","shape":[3072,64],"data_offsets":[0,393216]}})";
    const std::string vae_hdr = R"({"decoder.conv_in.weight":{"dtype":"BF16","shape":[512,16,3,3],"data_offsets":[0,147456]}})";
    mock.add_virtual_safetensors_shard(
        base + "transformer/diffusion_pytorch_model.safetensors", tr_hdr, 24000000000ULL
    );
    mock.add_virtual_safetensors_shard(
        base + "vae/diffusion_pytorch_model.safetensors", vae_hdr, 335000000ULL
    );

    auto res = mv::hf::inspect_hf_repo("black-forest-labs/FLUX.1-dev", mock);
    MV_ASSERT_TRUE(res.is_ok());
    const auto& ir = res.value();
    MV_ASSERT_EQ(ir.architecture, "flux");
    MV_ASSERT_EQ(ir.shards.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(ir.tensors.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(ir.tensors[0].name, "transformer.x_embedder.weight");
    MV_ASSERT_EQ(ir.tensors[1].name, "vae.decoder.conv_in.weight");
    MV_ASSERT_TRUE(ir.network_bytes_fetched < 2048ULL);
}
