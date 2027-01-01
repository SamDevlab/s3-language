/*
 * ASan/UBSan exercise for the C ABI shim only.
 * The native S3 exports are test stubs; this does not validate S3 kernels.
 */
#include "../../s3_compact/native_bridge.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

int64_t __s3mod_native_api__s3_native_rle_encode(
    const int16_t *input, int64_t input_length, int16_t *output, int64_t output_length) {
    (void)input;
    (void)input_length;
    assert(output_length >= 1);
    output[0] = 0;
    return 1;
}

int64_t __s3mod_native_api__s3_native_rle_decode(
    int64_t codec_id, const int16_t *payload, int64_t payload_length,
    int64_t expected_length, int16_t *output, int64_t output_length) {
    (void)codec_id;
    (void)payload;
    (void)payload_length;
    assert(output_length >= expected_length);
    for (int64_t i = 0; i < expected_length; ++i) output[i] = 42;
    return expected_length;
}

int64_t __s3mod_native_api__s3_native_lz_ext_encode(
    const int16_t *input, int64_t input_length, int16_t *output,
    int64_t output_length, int64_t *scratch, int64_t scratch_length) {
    (void)input;
    (void)input_length;
    (void)scratch;
    (void)scratch_length;
    assert(output_length >= 1);
    output[0] = 3;
    return 1;
}

int64_t __s3mod_native_api__s3_native_lz_ext_decode(
    int64_t codec_id, const int16_t *payload, int64_t payload_length,
    int64_t expected_length, int16_t *output, int64_t output_length) {
    (void)codec_id;
    (void)payload;
    (void)payload_length;
    assert(output_length >= expected_length);
    for (int64_t i = 0; i < expected_length; ++i) output[i] = 84;
    return expected_length;
}

int main(void) {
    const uint8_t input[] = {0, 1, 127, 255};
    uint8_t output[16] = {0};

    assert(s3c_v3_native_rle_encode(input, 4, output, sizeof(output)) == 1);
    assert(output[0] == 0);
    assert(s3c_v3_native_lz_ext_encode(input, 4, output, sizeof(output), 32, 4) == 1);
    assert(output[0] == 3);
    assert(s3c_v3_native_rle_encode(NULL, 1, output, sizeof(output)) == S3C_V3_NATIVE_INVALID_ARGUMENT);
    assert(s3c_v3_native_rle_encode(input, 4, output, 4) == S3C_V3_NATIVE_INVALID_ARGUMENT);
    assert(s3c_v3_native_lz_ext_encode(input, 4, output, 10, 32, 4) == S3C_V3_NATIVE_INVALID_ARGUMENT);

    assert(s3c_v3_native_rle_decode(1, input, 4, 4, output, sizeof(output)) == 4);
    for (int i = 0; i < 4; ++i) assert(output[i] == 42);
    assert(s3c_v3_native_lz_ext_decode(3, input, 4, 4, output, sizeof(output)) == 4);
    for (int i = 0; i < 4; ++i) assert(output[i] == 84);
    assert(s3c_v3_native_rle_decode(1, NULL, 1, 4, output, sizeof(output)) == S3C_V3_NATIVE_INVALID_ARGUMENT);
    assert(s3c_v3_native_lz_ext_decode(3, input, 4, 4, output, 3) == S3C_V3_NATIVE_INVALID_ARGUMENT);

    assert(s3c_v4_native_workspace_create(0) == NULL);
    void *workspace = s3c_v4_native_workspace_create(64);
    assert(workspace != NULL);
    assert(s3c_v4_native_workspace_rle_encode(workspace, input, 4, output, sizeof(output)) == 1);
    assert(s3c_v4_native_workspace_rle_encode(workspace, input, 4, output, 4) == S3C_V3_NATIVE_INVALID_ARGUMENT);
    assert(s3c_v4_native_workspace_lz_ext_encode(workspace, input, 4, output, sizeof(output), 32, 4) == 1);
    assert(s3c_v4_native_workspace_rle_decode(workspace, 1, input, 4, 4, output, sizeof(output)) == 4);
    assert(s3c_v4_native_workspace_lz_ext_decode(workspace, 3, input, 4, 4, output, sizeof(output)) == 4);
    assert(s3c_v4_native_workspace_rle_decode(workspace, 1, input, -1, 4, output, sizeof(output)) == S3C_V3_NATIVE_INVALID_ARGUMENT);
    s3c_v4_native_workspace_destroy(workspace);
    s3c_v4_native_workspace_destroy(NULL);

    puts("bridge sanitizer harness: PASS (C ABI shim only; S3 exports stubbed)");
    return 0;
}
