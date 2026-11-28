/* SPDX-License-Identifier: AGPL-3.0-or-later */

#include "modelviz.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int assert_true(int cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "C ABI test failed: %s\n", msg);
        return 0;
    }
    return 1;
}

int main(void) {
    if (!assert_true(mv_abi_version() == MV_ABI_VERSION, "ABI version mismatch")) {
        return 1;
    }

    mv_context_t* ctx = NULL;
    if (!assert_true(mv_context_create(&ctx) == MV_STATUS_OK && ctx != NULL, "context_create")) {
        return 1;
    }

    /* Build a minimal valid SafeTensors header in a raw C buffer and open via mv_open_buffer */
    const char* json_hdr =
        "{\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    const size_t hdr_len = strlen(json_hdr);
    uint8_t raw_buf[256];
    memset(raw_buf, 0, sizeof(raw_buf));
    for (size_t i = 0; i < 8; ++i) {
        raw_buf[i] = (uint8_t)((hdr_len >> (8 * i)) & 0xFFu);
    }
    memcpy(raw_buf + 8, json_hdr, hdr_len);
    const size_t total_len = 8 + hdr_len + 32;

    mv_open_options_t opts;
    mv_open_options_init(&opts);

    mv_model_t* model = NULL;
    mv_status_code_t st = mv_open_buffer(
        ctx, raw_buf, total_len, "memory_test.safetensors", &opts, &model
    );
    if (!assert_true(st == MV_STATUS_OK && model != NULL, mv_context_last_error_message(ctx))) {
        mv_context_destroy(ctx);
        return 1;
    }

    mv_model_summary_t summary;
    if (!assert_true(
            mv_model_get_summary(model, &summary) == MV_STATUS_OK, "mv_model_get_summary"
        )) {
        mv_model_destroy(model);
        mv_context_destroy(ctx);
        return 1;
    }

    if (!assert_true(summary.format == MV_FORMAT_SAFETENSORS_SINGLE, "format check") ||
        !assert_true(summary.tensor_count == 1, "tensor_count check") ||
        !assert_true(summary.total_parameters == 16, "total_parameters check") ||
        !assert_true(summary.total_weight_bytes == 32, "total_weight_bytes check")) {
        mv_model_destroy(model);
        mv_context_destroy(ctx);
        return 1;
    }

    mv_tensor_view_t tv;
    if (!assert_true(mv_model_get_tensor(model, 0, &tv) == MV_STATUS_OK, "mv_model_get_tensor") ||
        !assert_true(strcmp(tv.name, "embed.weight") == 0, "tensor name") ||
        !assert_true(strcmp(tv.dtype, "BF16") == 0, "tensor dtype") ||
        !assert_true(tv.n_dims == 2 && tv.dims[0] == 4 && tv.dims[1] == 4, "tensor dims")) {
        mv_model_destroy(model);
        mv_context_destroy(ctx);
        return 1;
    }

    char* json_out = NULL;
    size_t json_out_len = 0;
    if (!assert_true(
            mv_model_to_json(model, false, &json_out, &json_out_len) == MV_STATUS_OK &&
                json_out != NULL && json_out_len > 20,
            "mv_model_to_json"
        )) {
        mv_model_destroy(model);
        mv_context_destroy(ctx);
        return 1;
    }
    mv_string_free(json_out);

    mv_model_destroy(model);
    mv_context_destroy(ctx);
    printf("[ PASS ] Pure C17 ABI lifecycle & buffer inspection verified.\n");
    return 0;
}
