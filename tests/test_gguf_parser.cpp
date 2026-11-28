// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "common/endian.hpp"
#include "formats/gguf_parser.hpp"
#include "platform/file_source.hpp"

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

class GgufBinaryBuilder {
public:
    void u8(uint8_t v) { buf_.push_back(static_cast<std::byte>(v)); }
    void u16(uint16_t v) {
        u8(static_cast<uint8_t>(v & 0xFF));
        u8(static_cast<uint8_t>((v >> 8) & 0xFF));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) u8(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) u8(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    }
    void f32(float v) { u32(std::bit_cast<uint32_t>(v)); }
    void str(std::string_view sv) {
        u64(sv.size());
        for (char c : sv) u8(static_cast<uint8_t>(c));
    }
    void kv_string(std::string_view key, std::string_view val) {
        str(key);
        u32(8); // GGUF_TYPE_STRING
        str(val);
    }
    void kv_u32(std::string_view key, uint32_t val) {
        str(key);
        u32(4); // GGUF_TYPE_UINT32
        u32(val);
    }
    void kv_f32(std::string_view key, float val) {
        str(key);
        u32(6); // GGUF_TYPE_FLOAT32
        f32(val);
    }
    void kv_bool(std::string_view key, bool val) {
        str(key);
        u32(7); // GGUF_TYPE_BOOL
        u8(val ? 1 : 0);
    }
    void kv_str_array(std::string_view key, const std::vector<std::string>& items) {
        str(key);
        u32(9); // GGUF_TYPE_ARRAY
        u32(8); // elem_type = STRING
        u64(items.size());
        for (const auto& s : items) str(s);
    }
    void tensor_info(
        std::string_view name,
        const std::vector<uint64_t>& dims,
        uint32_t ggml_type,
        uint64_t rel_offset
    ) {
        str(name);
        u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) u64(d);
        u32(ggml_type);
        u64(rel_offset);
    }
    void pad_to_alignment(size_t alignment, size_t extra_payload_bytes) {
        const size_t aligned = static_cast<size_t>(mv::align_up_u64(buf_.size(), alignment));
        buf_.resize(aligned + extra_payload_bytes, std::byte{0xAA});
    }

    const std::vector<std::byte>& bytes() const { return buf_; }

private:
    std::vector<std::byte> buf_;
};

GgufBinaryBuilder build_synthetic_gguf(uint32_t version) {
    GgufBinaryBuilder b;
    b.u8('G'); b.u8('G'); b.u8('U'); b.u8('F');
    b.u32(version);
    b.u64(4); // tensor_count = 4
    b.u64(6); // metadata_kv_count = 6

    b.kv_string("general.architecture", "llama");
    b.kv_string("general.name", "Synthetic-Llama-MoE");
    b.kv_u32("general.alignment", 32);
    b.kv_u32("llama.block_count", 32);
    b.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);

    // 100-token vocabulary array to test preview truncation vs exact total_count
    std::vector<std::string> vocab;
    vocab.reserve(100);
    for (int i = 0; i < 100; ++i) {
        vocab.push_back("tok_" + std::to_string(i));
    }
    b.kv_str_array("tokenizer.ggml.tokens", vocab);

    // Tensor 0: token_embd.weight [4096, 32000] Q4_K (type 12: block=256, type_size=144)
    // blocks_per_row = 4096 / 256 = 16 -> row_bytes = 16 * 144 = 2304 -> * 32000? Keep payload compact for disk test:
    // Use [512, 64] Q4_K -> (512/256)*144 * 64 = 18432 bytes
    const uint64_t t0_bytes = (512ULL / 256ULL) * 144ULL * 64ULL; // 18432
    // Tensor 1: blk.0.attn_q.weight [512, 512] IQ2_XXS (type 16: block=256, type_size=66)
    const uint64_t t1_bytes = (512ULL / 256ULL) * 66ULL * 512ULL; // 67584
    // Tensor 2: blk.0.attn_norm.weight [512] F32 (type 0: 4 bytes)
    const uint64_t t2_bytes = 512ULL * 4ULL; // 2048
    // Tensor 3: output.weight [512, 64] BF16 (type 30: 2 bytes)
    const uint64_t t3_bytes = 512ULL * 64ULL * 2ULL; // 65536

    uint64_t off = 0;
    b.tensor_info("token_embd.weight", {512, 64}, 12 /* Q4_K */, off);
    off += t0_bytes;
    b.tensor_info("blk.0.attn_q.weight", {512, 512}, 16 /* IQ2_XXS */, off);
    off += t1_bytes;
    b.tensor_info("blk.0.attn_norm.weight", {512}, 0 /* F32 */, off);
    off += t2_bytes;
    b.tensor_info("output.weight", {512, 64}, 30 /* BF16 */, off);
    off += t3_bytes;

    b.pad_to_alignment(32, static_cast<size_t>(off));
    return b;
}

} // namespace

MV_TEST(gguf_parser, parses_v2_and_v3_kquants_iquants_zero_copy) {
    for (uint32_t ver : {2U, 3U}) {
        const auto builder = build_synthetic_gguf(ver);
        auto src = mv::platform::make_borrowed_buffer_source(
            builder.bytes(), "synthetic_v" + std::to_string(ver) + ".gguf"
        );

        mv::ParseOptions opts;
        opts.max_inline_array_elements = 16;
        auto res = mv::formats::parse_gguf(*src, opts);
        MV_ASSERT_TRUE(res.is_ok());

        const auto& ir = res.value();
        MV_ASSERT_EQ(ir.format, MV_FORMAT_GGUF);
        MV_ASSERT_EQ(ir.format_version, ver);
        MV_ASSERT_EQ(ir.architecture, "llama");
        MV_ASSERT_EQ(ir.model_name, "Synthetic-Llama-MoE");
        MV_ASSERT_EQ(ir.metadata_kv_count, 6ULL);
        MV_ASSERT_EQ(ir.tensors.size(), static_cast<size_t>(4));

        // Verify K-quant Q4_K (4.5 bpw) and I-quant IQ2_XXS (2.0625 bpw)
        MV_ASSERT_EQ(ir.tensors[0].dtype, "Q4_K");
        MV_ASSERT_EQ(ir.tensors[0].byte_size, 18432ULL);
        MV_ASSERT_NEAR(ir.tensors[0].bits_per_weight, 4.5, 1e-6);

        MV_ASSERT_EQ(ir.tensors[1].dtype, "IQ2_XXS");
        MV_ASSERT_EQ(ir.tensors[1].byte_size, 67584ULL);
        MV_ASSERT_NEAR(ir.tensors[1].bits_per_weight, 2.0625, 1e-6);

        MV_ASSERT_EQ(ir.tensors[2].dtype, "F32");
        MV_ASSERT_EQ(ir.tensors[3].dtype, "BF16");

        const uint64_t expected_params = (512ULL * 64ULL) + (512ULL * 512ULL) + 512ULL + (512ULL * 64ULL);
        const uint64_t expected_bytes = 18432ULL + 67584ULL + 2048ULL + 65536ULL;
        MV_ASSERT_EQ(ir.total_parameters, expected_params);
        MV_ASSERT_EQ(ir.total_weight_bytes, expected_bytes);

        // Check tokenizer array recorded exact total_count=100 while truncating inline elements to 16
        const auto& tok_meta = ir.metadata.back();
        MV_ASSERT_EQ(tok_meta.key, "tokenizer.ggml.tokens");
        const auto& arr = std::get<mv::MetadataArray>(tok_meta.value);
        MV_ASSERT_EQ(arr.total_count, 100ULL);
        MV_ASSERT_TRUE(arr.truncated);
        MV_ASSERT_EQ(arr.elements.size(), static_cast<size_t>(16));
    }
}

MV_TEST(gguf_parser, rejects_corrupt_and_truncated_gguf_headers) {
    const auto valid = build_synthetic_gguf(3);
    // Truncate right inside the metadata / tensor directory
    std::span<const std::byte> truncated(valid.bytes().data(), 60);
    auto src = mv::platform::make_borrowed_buffer_source(truncated, "truncated.gguf");
    auto res = mv::formats::parse_gguf(*src);
    MV_ASSERT_FALSE(res.is_ok());
    MV_ASSERT_EQ(res.status().code(), mv::StatusCode::CorruptHeader);

    // Unsupported GGUF v1
    auto v1_bytes = valid.bytes();
    v1_bytes[4] = std::byte{1};
    auto v1_src = mv::platform::make_borrowed_buffer_source(v1_bytes, "v1.gguf");
    auto v1_res = mv::formats::parse_gguf(*v1_src);
    MV_ASSERT_FALSE(v1_res.is_ok());
    MV_ASSERT_EQ(v1_res.status().code(), mv::StatusCode::UnsupportedFormat);

    // Crafted array count pre-allocation bomb with retain_full_arrays=true must fail cleanly
    GgufBinaryBuilder bomb;
    bomb.u8('G'); bomb.u8('G'); bomb.u8('U'); bomb.u8('F');
    bomb.u32(3);
    bomb.u64(0); // tensor_count
    bomb.u64(1); // kv_count
    bomb.str("evil.array");
    bomb.u32(9); // GGUF_VAL_ARRAY
    bomb.u32(8); // GGUF_VAL_STRING
    bomb.u64(100000000000ULL); // 100 billion elements in a ~50 byte file
    auto bomb_src = mv::platform::make_borrowed_buffer_source(bomb.bytes(), "bomb.gguf");
    mv::ParseOptions full_opts;
    full_opts.retain_full_arrays = true;
    auto bomb_res = mv::formats::parse_gguf(*bomb_src, full_opts);
    MV_ASSERT_FALSE(bomb_res.is_ok());
    MV_ASSERT_EQ(bomb_res.status().code(), mv::StatusCode::CorruptHeader);

    // File truncated right at tensor_data_base (0 payload bytes while tensor expects 2048 bytes)
    GgufBinaryBuilder trunc_payload;
    trunc_payload.u8('G'); trunc_payload.u8('G'); trunc_payload.u8('U'); trunc_payload.u8('F');
    trunc_payload.u32(3);
    trunc_payload.u64(1);
    trunc_payload.u64(0);
    trunc_payload.tensor_info("w.weight", {512}, 0 /* F32 = 2048 bytes */, 0);
    trunc_payload.pad_to_alignment(32, 0); // 0 payload bytes!
    auto tp_src = mv::platform::make_borrowed_buffer_source(trunc_payload.bytes(), "trunc.gguf");
    auto tp_res = mv::formats::parse_gguf(*tp_src);
    MV_ASSERT_FALSE(tp_res.is_ok());
    MV_ASSERT_EQ(tp_res.status().code(), mv::StatusCode::CorruptHeader);
}
