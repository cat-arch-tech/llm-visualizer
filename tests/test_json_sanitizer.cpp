// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"
#include "json/json_sanitized.hpp"

#include <cmath>
#include <string_view>

MV_TEST(json_sanitizer, mamba2_infinity_and_nan_tokens) {
    constexpr std::string_view kMamba2Config = R"({
        "architectures": ["Mamba2ForCausalLM"],
        "model_type": "mamba2",
        "hidden_size": 4096,
        "num_hidden_layers": 64,
        "state_size": 128,
        "time_step_limit": [0.0, Infinity],
        "time_step_min": -Infinity,
        "positive_inf": +Infinity,
        "weird_metric": NaN,
        "signed_nan": -NaN
    })";

    // Strict RFC 8259 parser must reject bare Infinity/NaN
    auto strict_res = mv::json::parse_strict_json(kMamba2Config);
    MV_ASSERT_FALSE(strict_res.is_ok());

    // Lenient pre-pass sanitizer must succeed and produce strict RFC 8259 JSON
    auto lenient_res = mv::json::parse_lenient_json(kMamba2Config);
    MV_ASSERT_TRUE(lenient_res.is_ok());

    const auto& doc = lenient_res.value();
    MV_ASSERT_TRUE(doc.had_nonstandard_tokens());
    MV_ASSERT_EQ(doc.nonstandard_token_count(), static_cast<size_t>(5));

    // Verify sanitized text parses cleanly under strict RFC 8259 yyjson
    auto reparsed = mv::json::parse_strict_json(doc.sanitized_text());
    MV_ASSERT_TRUE(reparsed.is_ok());

    yyjson_val* root = doc.root();
    MV_ASSERT_EQ(*mv::json::get_str(yyjson_obj_get(root, "model_type")), "mamba2");
    MV_ASSERT_EQ(*mv::json::get_u64(yyjson_obj_get(root, "num_hidden_layers")), 64ULL);

    yyjson_val* ts_limit = yyjson_obj_get(root, "time_step_limit");
    MV_ASSERT_TRUE(yyjson_is_arr(ts_limit));
    const auto lo = mv::json::get_number_or_inf_nan(yyjson_arr_get(ts_limit, 0));
    const auto hi = mv::json::get_number_or_inf_nan(yyjson_arr_get(ts_limit, 1));
    MV_ASSERT_TRUE(lo.has_value() && *lo == 0.0);
    MV_ASSERT_TRUE(hi.has_value() && std::isinf(*hi) && *hi > 0.0);

    const auto neg_inf = mv::json::get_number_or_inf_nan(yyjson_obj_get(root, "time_step_min"));
    MV_ASSERT_TRUE(neg_inf.has_value() && std::isinf(*neg_inf) && *neg_inf < 0.0);

    const auto nan_val = mv::json::get_number_or_inf_nan(yyjson_obj_get(root, "weird_metric"));
    MV_ASSERT_TRUE(nan_val.has_value() && std::isnan(*nan_val));
}

MV_TEST(json_sanitizer, preserves_strings_containing_infinity_and_escapes) {
    constexpr std::string_view kConfigWithStrings = R"({
        "model_name": "To Infinity and Beyond: -Infinity / NaN \"Infinity\" edition",
        "escaped_backslash": "path\\to\\",
        "after_escaped_backslash": Infinity,
        "identifier_not_inf": "InfinityPool"
    })";

    auto res = mv::json::parse_lenient_json(kConfigWithStrings);
    MV_ASSERT_TRUE(res.is_ok());
    MV_ASSERT_EQ(res.value().nonstandard_token_count(), static_cast<size_t>(1));

    yyjson_val* root = res.value().root();
    MV_ASSERT_EQ(
        *mv::json::get_str(yyjson_obj_get(root, "model_name")),
        "To Infinity and Beyond: -Infinity / NaN \"Infinity\" edition"
    );
    MV_ASSERT_EQ(
        *mv::json::get_str(yyjson_obj_get(root, "escaped_backslash")),
        "path\\to\\"
    );
    const auto inf_v = mv::json::get_number_or_inf_nan(
        yyjson_obj_get(root, "after_escaped_backslash")
    );
    MV_ASSERT_TRUE(inf_v.has_value() && std::isinf(*inf_v) && *inf_v > 0.0);
}
