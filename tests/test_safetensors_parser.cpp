// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "formats/loader.hpp"
#include "formats/safetensors_parser.hpp"
#include "platform/file_source.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::vector<std::byte> build_safetensors_blob(std::string_view header_json, size_t payload_bytes) {
    const uint64_t n = header_json.size();
    std::vector<std::byte> out;
    out.reserve(8 + header_json.size() + payload_bytes);
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::byte>((n >> (8 * i)) & 0xFF));
    }
    for (char c : header_json) {
        out.push_back(static_cast<std::byte>(c));
    }
    out.resize(out.size() + payload_bytes, std::byte{0});
    return out;
}

void write_bytes(const std::filesystem::path& p, const std::vector<std::byte>& bytes) {
    std::ofstream ofs(p, std::ios::binary);
    MV_ASSERT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void write_text(const std::filesystem::path& p, std::string_view text) {
    std::ofstream ofs(p, std::ios::binary);
    MV_ASSERT_TRUE(ofs.good());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

MV_TEST(safetensors_parser, single_file_and_sharded_index_with_mamba2_config) {
    const auto dir = std::filesystem::temp_directory_path() / "modelviz_test_safetensors_sharded";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    // Shard 1: embed_tokens [1024, 256] BF16 (524,288 bytes) + in_proj [512, 256] F8_E4M3 (131,072 bytes)
    constexpr std::string_view kShard1Header = R"({
        "__metadata__": {"format": "pt"},
        "backbone.embeddings.weight": {
            "dtype": "BF16",
            "shape": [1024, 256],
            "data_offsets": [0, 524288]
        },
        "backbone.layers.0.mixer.in_proj.weight": {
            "dtype": "F8_E4M3",
            "shape": [512, 256],
            "data_offsets": [524288, 655360]
        }
    })";

    // Shard 2: A_log [64] F32 (256 bytes) + lm_head [1024, 256] BF16 (524,288 bytes)
    constexpr std::string_view kShard2Header = R"({
        "__metadata__": {"format": "pt"},
        "backbone.layers.0.mixer.A_log": {
            "dtype": "F32",
            "shape": [64],
            "data_offsets": [0, 256]
        },
        "lm_head.weight": {
            "dtype": "BF16",
            "shape": [1024, 256],
            "data_offsets": [256, 524544]
        }
    })";

    write_bytes(dir / "model-00001-of-00002.safetensors", build_safetensors_blob(kShard1Header, 655360));
    write_bytes(dir / "model-00002-of-00002.safetensors", build_safetensors_blob(kShard2Header, 524544));

    write_text(dir / "model.safetensors.index.json", R"({
        "metadata": {"total_size": 1179904},
        "weight_map": {
            "backbone.embeddings.weight": "model-00001-of-00002.safetensors",
            "backbone.layers.0.mixer.in_proj.weight": "model-00001-of-00002.safetensors",
            "backbone.layers.0.mixer.A_log": "model-00002-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors"
        }
    })");

    // Sibling config.json with non-standard Python Infinity token
    write_text(dir / "config.json", R"({
        "model_type": "nemotron_h",
        "hybrid_override_pattern": "MEMEM*EM",
        "time_step_limit": [0.0, Infinity]
    })");

    const auto u8dir = dir.u8string();
    const std::string dir_utf8(reinterpret_cast<const char*>(u8dir.data()), u8dir.size());

    // Open directory directly (auto-discovers model.safetensors.index.json + 2 shards + config.json)
    auto res = mv::formats::open_local_path(dir_utf8);
    MV_ASSERT_TRUE(res.is_ok());

    const auto& ir = res.value();
    MV_ASSERT_EQ(ir.format, MV_FORMAT_SAFETENSORS_SHARDED);
    MV_ASSERT_EQ(ir.architecture, "nemotron_h");
    MV_ASSERT_EQ(ir.shards.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(ir.tensors.size(), static_cast<size_t>(4));
    MV_ASSERT_TRUE(ir.has_config_json);
    MV_ASSERT_TRUE(ir.config_had_nonstandard_json);
    MV_ASSERT_EQ(ir.total_weight_bytes, 655360ULL + 524544ULL);

    // Also test opening single shard file directly with stdio backend
    mv::ParseOptions stdio_opts;
    stdio_opts.file_backend = MV_FILE_BACKEND_STDIO;
    const auto shard1_u8 = (dir / "model-00001-of-00002.safetensors").u8string();
    auto single_res = mv::formats::open_local_path(
        std::string(reinterpret_cast<const char*>(shard1_u8.data()), shard1_u8.size()),
        stdio_opts
    );
    MV_ASSERT_TRUE(single_res.is_ok());
    MV_ASSERT_EQ(single_res.value().format, MV_FORMAT_SAFETENSORS_SINGLE);
    MV_ASSERT_EQ(single_res.value().io_backend, "stdio");
    MV_ASSERT_EQ(single_res.value().tensors.size(), static_cast<size_t>(2));

    std::filesystem::remove_all(dir, ec);
}

MV_TEST(safetensors_parser, rejects_mismatched_offsets_and_overflow) {
    // Shape [16, 16] F32 = 1024 bytes, but data_offsets claims [0, 512]
    constexpr std::string_view kBadOffsetsHeader = R"({
        "bad_tensor": {
            "dtype": "F32",
            "shape": [16, 16],
            "data_offsets": [0, 512]
        }
    })";
    const auto blob = build_safetensors_blob(kBadOffsetsHeader, 1024);
    auto src = mv::platform::make_borrowed_buffer_source(blob, "bad.safetensors");
    auto res = mv::formats::parse_safetensors_single(*src);
    MV_ASSERT_FALSE(res.is_ok());
    MV_ASSERT_EQ(res.status().code(), mv::StatusCode::CorruptHeader);

    // Overlapping data_offsets [0, 16] and [8, 24] must be rejected
    constexpr std::string_view kOverlapHeader = R"({
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}
    })";
    const auto overlap_blob = build_safetensors_blob(kOverlapHeader, 24);
    auto ov_src = mv::platform::make_borrowed_buffer_source(overlap_blob, "overlap.safetensors");
    auto ov_res = mv::formats::parse_safetensors_single(*ov_src);
    MV_ASSERT_FALSE(ov_res.is_ok());
    MV_ASSERT_EQ(ov_res.status().code(), mv::StatusCode::CorruptHeader);

    // Truncated immediately after header (0 payload bytes when tensor expects 16 bytes)
    constexpr std::string_view kTruncPayloadHeader = R"({
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}
    })";
    const auto trunc_blob = build_safetensors_blob(kTruncPayloadHeader, 0);
    auto tr_src = mv::platform::make_borrowed_buffer_source(trunc_blob, "trunc.safetensors");
    auto tr_res = mv::formats::parse_safetensors_single(*tr_src);
    MV_ASSERT_FALSE(tr_res.is_ok());
    MV_ASSERT_EQ(tr_res.status().code(), mv::StatusCode::CorruptHeader);
}

MV_TEST(safetensors_parser, discovers_custom_single_safetensors_filename_in_directory) {
    const auto dir = std::filesystem::temp_directory_path() / "modelviz_test_custom_st_dir";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    constexpr std::string_view kHdr = R"({"proj.weight":{"dtype":"BF16","shape":[8,8],"data_offsets":[0,128]}})";
    write_bytes(dir / "diffusion_pytorch_model.safetensors", build_safetensors_blob(kHdr, 128));
    write_text(dir / "config.json", R"({"model_type": "flux"})");

    const auto u8dir = dir.u8string();
    auto res = mv::formats::open_local_path(
        std::string(reinterpret_cast<const char*>(u8dir.data()), u8dir.size())
    );
    MV_ASSERT_TRUE(res.is_ok());
    MV_ASSERT_EQ(res.value().format, MV_FORMAT_SAFETENSORS_SINGLE);
    MV_ASSERT_EQ(res.value().architecture, "flux");
    MV_ASSERT_EQ(res.value().tensors.size(), static_cast<size_t>(1));

    std::filesystem::remove_all(dir, ec);
}

MV_TEST(safetensors_parser, loads_local_diffusers_model_index_pipeline) {
    const auto dir = std::filesystem::temp_directory_path() / "modelviz_test_diffusers_pipeline";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir / "transformer");
    std::filesystem::create_directories(dir / "vae");

    write_text(dir / "model_index.json", R"({
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"]
    })");

    write_text(dir / "transformer" / "config.json", R"({
        "model_type": "flux",
        "num_layers": 19,
        "num_single_layers": 38
    })");
    constexpr std::string_view kTrHdr = R"({"x_embedder.weight":{"dtype":"BF16","shape":[16,8],"data_offsets":[0,256]}})";
    write_bytes(dir / "transformer" / "diffusion_pytorch_model.safetensors", build_safetensors_blob(kTrHdr, 256));

    constexpr std::string_view kVaeHdr = R"({"decoder.conv_in.weight":{"dtype":"BF16","shape":[8,4],"data_offsets":[0,64]}})";
    write_bytes(dir / "vae" / "diffusion_pytorch_model.safetensors", build_safetensors_blob(kVaeHdr, 64));

    const auto u8dir = dir.u8string();
    auto res = mv::formats::open_local_path(
        std::string(reinterpret_cast<const char*>(u8dir.data()), u8dir.size())
    );
    MV_ASSERT_TRUE(res.is_ok());
    MV_ASSERT_EQ(res.value().architecture, "flux");
    MV_ASSERT_EQ(res.value().shards.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(res.value().tensors.size(), static_cast<size_t>(2));
    MV_ASSERT_EQ(res.value().tensors[0].name, "transformer.x_embedder.weight");
    MV_ASSERT_EQ(res.value().tensors[1].name, "vae.decoder.conv_in.weight");

    // Also verify opening `model_index.json` directly as a file path works identically
    const auto idx_u8 = (dir / "model_index.json").u8string();
    auto file_res = mv::formats::open_local_path(
        std::string(reinterpret_cast<const char*>(idx_u8.data()), idx_u8.size())
    );
    MV_ASSERT_TRUE(file_res.is_ok());
    MV_ASSERT_EQ(file_res.value().tensors.size(), static_cast<size_t>(2));

    std::filesystem::remove_all(dir, ec);
}
