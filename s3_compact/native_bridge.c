#include "native_bridge.h"

#include <stdlib.h>
#include <string.h>

#define S3C_HASH_SPACE 65536
#define S3C_LZ_EXT_CODEC 3

extern int64_t __s3mod_native_api__s3_native_rle_encode(
    const int16_t *input, int64_t input_length, int16_t *output, int64_t output_length);
extern int64_t __s3mod_native_api__s3_native_rle_decode(
    int64_t codec_id, const int16_t *payload, int64_t payload_length,
    int64_t expected_length, int16_t *output, int64_t output_length);
extern int64_t __s3mod_native_api__s3_native_lz_ext_encode(
    const int16_t *input, int64_t input_length, int16_t *output,
    int64_t output_length, int64_t *scratch, int64_t scratch_length);
extern int64_t __s3mod_native_api__s3_native_lz_ext_decode(
    int64_t codec_id, const int16_t *payload, int64_t payload_length,
    int64_t expected_length, int16_t *output, int64_t output_length);

static int16_t *s3c_expand_bytes(const uint8_t *input, int64_t length) {
    size_t count = (size_t)(length > 0 ? length : 1);
    int16_t *expanded = (int16_t *)calloc(count, sizeof(int16_t));
    if (expanded == NULL) return NULL;
    for (int64_t index = 0; index < length; ++index) expanded[index] = input[index];
    return expanded;
}

static int64_t s3c_copy_trytes(const int16_t *input, int64_t length, uint8_t *output) {
    for (int64_t index = 0; index < length; ++index) {
        if (input[index] < 0 || input[index] > 255) return -3;
        output[index] = (uint8_t)input[index];
    }
    return length;
}

int64_t s3c_v3_native_rle_encode(
    const uint8_t *input, int64_t input_length, uint8_t *output, int64_t output_capacity) {
    if (input_length < 0 || input_length > S3C_V3_NATIVE_MAX_BLOCK_BYTES ||
        output_capacity < input_length + 1 || output == NULL ||
        (input_length > 0 && input == NULL)) return -1;

    int16_t *expanded = s3c_expand_bytes(input, input_length);
    int16_t *encoded = (int16_t *)calloc((size_t)output_capacity, sizeof(int16_t));
    if (expanded == NULL || encoded == NULL) {
        free(expanded);
        free(encoded);
        return -2;
    }

    int64_t result_length = __s3mod_native_api__s3_native_rle_encode(
        expanded, input_length, encoded, output_capacity);
    if (result_length < 1 || result_length > output_capacity) {
        free(expanded);
        free(encoded);
        return -3;
    }
    int64_t copied = s3c_copy_trytes(encoded, result_length, output);
    free(expanded);
    free(encoded);
    return copied < 0 ? copied : result_length;
}

int64_t s3c_v3_native_lz_ext_encode(
    const uint8_t *input, int64_t input_length, uint8_t *output,
    int64_t output_capacity, int64_t window_size, int64_t chain_limit) {
    if (input_length < 0 || input_length > S3C_V3_NATIVE_MAX_BLOCK_BYTES ||
        output == NULL ||
        (input_length > 0 && input == NULL) || window_size < 1 || window_size > 65535 ||
        chain_limit < 1 || chain_limit > 128) return -1;
    int64_t required_output = input_length * 2 + 3;
    if (output_capacity < required_output) return -1;

    int64_t scratch_length = S3C_HASH_SPACE + input_length + 2;
    int16_t *expanded = s3c_expand_bytes(input, input_length);
    int16_t *encoded = (int16_t *)calloc((size_t)output_capacity, sizeof(int16_t));
    int64_t *scratch = (int64_t *)calloc((size_t)scratch_length, sizeof(int64_t));
    if (expanded == NULL || encoded == NULL || scratch == NULL) {
        free(expanded);
        free(encoded);
        free(scratch);
        return -2;
    }
    scratch[S3C_HASH_SPACE + input_length] = window_size;
    scratch[S3C_HASH_SPACE + input_length + 1] = chain_limit;

    int64_t result_length = __s3mod_native_api__s3_native_lz_ext_encode(
        expanded, input_length, encoded, output_capacity, scratch, scratch_length);
    if (result_length < 1 || result_length > output_capacity) {
        free(expanded);
        free(encoded);
        free(scratch);
        return -3;
    }
    int64_t copied = s3c_copy_trytes(encoded, result_length, output);
    free(expanded);
    free(encoded);
    free(scratch);
    return copied < 0 ? copied : result_length;
}

static int64_t s3c_decode(
    int64_t (*decoder)(int64_t, const int16_t *, int64_t, int64_t, int16_t *, int64_t),
    int64_t codec_id, const uint8_t *payload, int64_t payload_length,
    int64_t expected_length, uint8_t *output, int64_t output_capacity) {
    if (payload_length < 0 || payload_length > S3C_V3_NATIVE_MAX_BLOCK_BYTES ||
        expected_length < 0 || expected_length > S3C_V3_NATIVE_MAX_BLOCK_BYTES ||
        output_capacity < expected_length || output == NULL ||
        (payload_length > 0 && payload == NULL)) return -1;

    int16_t *expanded = s3c_expand_bytes(payload, payload_length);
    int16_t *decoded = (int16_t *)calloc((size_t)(expected_length > 0 ? expected_length : 1), sizeof(int16_t));
    if (expanded == NULL || decoded == NULL) {
        free(expanded);
        free(decoded);
        return -2;
    }
    int64_t result_length = decoder(
        codec_id, expanded, payload_length, expected_length, decoded, expected_length);
    if (result_length != expected_length) {
        free(expanded);
        free(decoded);
        return -3;
    }
    int64_t copied = s3c_copy_trytes(decoded, result_length, output);
    free(expanded);
    free(decoded);
    return copied < 0 ? copied : result_length;
}

typedef struct {
    int64_t max_block_bytes;
    int64_t encoded_capacity;
    int64_t scratch_capacity;
    int16_t *expanded;
    int16_t *encoded;
    int16_t *decoded;
    int64_t *scratch;
} S3CWorkspace;

static void s3c_wipe(void *buffer, size_t length) {
    volatile uint8_t *bytes = (volatile uint8_t *)buffer;
    for (size_t index = 0; index < length; ++index) bytes[index] = 0;
}

void *s3c_v4_native_workspace_create(int64_t max_block_bytes) {
    if (max_block_bytes < 1 || max_block_bytes > S3C_V3_NATIVE_MAX_BLOCK_BYTES) return NULL;
    S3CWorkspace *workspace = (S3CWorkspace *)calloc(1, sizeof(S3CWorkspace));
    if (workspace == NULL) return NULL;
    workspace->max_block_bytes = max_block_bytes;
    workspace->encoded_capacity = max_block_bytes * 2 + 3;
    workspace->scratch_capacity = S3C_HASH_SPACE + max_block_bytes + 2;
    workspace->expanded = (int16_t *)calloc((size_t)max_block_bytes, sizeof(int16_t));
    workspace->encoded = (int16_t *)calloc((size_t)workspace->encoded_capacity, sizeof(int16_t));
    workspace->decoded = (int16_t *)calloc((size_t)max_block_bytes, sizeof(int16_t));
    workspace->scratch = (int64_t *)calloc((size_t)workspace->scratch_capacity, sizeof(int64_t));
    if (workspace->expanded == NULL || workspace->encoded == NULL ||
        workspace->decoded == NULL || workspace->scratch == NULL) {
        s3c_v4_native_workspace_destroy(workspace);
        return NULL;
    }
    return workspace;
}

void s3c_v4_native_workspace_destroy(void *opaque_workspace) {
    S3CWorkspace *workspace = (S3CWorkspace *)opaque_workspace;
    if (workspace == NULL) return;
    if (workspace->expanded != NULL) {
        s3c_wipe(workspace->expanded, (size_t)workspace->max_block_bytes * sizeof(int16_t));
        free(workspace->expanded);
    }
    if (workspace->encoded != NULL) {
        s3c_wipe(workspace->encoded, (size_t)workspace->encoded_capacity * sizeof(int16_t));
        free(workspace->encoded);
    }
    if (workspace->decoded != NULL) {
        s3c_wipe(workspace->decoded, (size_t)workspace->max_block_bytes * sizeof(int16_t));
        free(workspace->decoded);
    }
    if (workspace->scratch != NULL) {
        s3c_wipe(workspace->scratch, (size_t)workspace->scratch_capacity * sizeof(int64_t));
        free(workspace->scratch);
    }
    s3c_wipe(workspace, sizeof(*workspace));
    free(workspace);
}

static int s3c_workspace_valid(const S3CWorkspace *workspace) {
    return workspace != NULL && workspace->expanded != NULL && workspace->encoded != NULL &&
        workspace->decoded != NULL && workspace->scratch != NULL;
}

static void s3c_workspace_expand(S3CWorkspace *workspace, const uint8_t *input, int64_t length) {
    for (int64_t index = 0; index < length; ++index) workspace->expanded[index] = input[index];
}

int64_t s3c_v4_native_workspace_rle_encode(
    void *opaque_workspace, const uint8_t *input, int64_t input_length,
    uint8_t *output, int64_t output_capacity) {
    S3CWorkspace *workspace = (S3CWorkspace *)opaque_workspace;
    if (!s3c_workspace_valid(workspace) || input_length < 0 ||
        input_length > workspace->max_block_bytes || output == NULL ||
        output_capacity < input_length + 1 || (input_length > 0 && input == NULL)) return -1;
    s3c_workspace_expand(workspace, input, input_length);
    int64_t length = __s3mod_native_api__s3_native_rle_encode(
        workspace->expanded, input_length, workspace->encoded, workspace->encoded_capacity);
    if (length < 1 || length > workspace->encoded_capacity || length > output_capacity) return -3;
    int64_t copied = s3c_copy_trytes(workspace->encoded, length, output);
    return copied < 0 ? copied : length;
}

int64_t s3c_v4_native_workspace_lz_ext_encode(
    void *opaque_workspace, const uint8_t *input, int64_t input_length,
    uint8_t *output, int64_t output_capacity,
    int64_t window_size, int64_t chain_limit) {
    S3CWorkspace *workspace = (S3CWorkspace *)opaque_workspace;
    if (!s3c_workspace_valid(workspace) || input_length < 0 ||
        input_length > workspace->max_block_bytes || output == NULL ||
        output_capacity < input_length * 2 + 3 ||
        (input_length > 0 && input == NULL) || window_size < 1 || window_size > 65535 ||
        chain_limit < 1 || chain_limit > 128) return -1;
    s3c_workspace_expand(workspace, input, input_length);
    /* Heads use zero as the empty marker; predecessor cells are rewritten before use. */
    memset(workspace->scratch, 0, S3C_HASH_SPACE * sizeof(int64_t));
    int64_t scratch_length = S3C_HASH_SPACE + input_length + 2;
    workspace->scratch[S3C_HASH_SPACE + input_length] = window_size;
    workspace->scratch[S3C_HASH_SPACE + input_length + 1] = chain_limit;
    int64_t length = __s3mod_native_api__s3_native_lz_ext_encode(
        workspace->expanded, input_length, workspace->encoded, workspace->encoded_capacity,
        workspace->scratch, scratch_length);
    if (length < 1 || length > workspace->encoded_capacity || length > output_capacity) return -3;
    int64_t copied = s3c_copy_trytes(workspace->encoded, length, output);
    return copied < 0 ? copied : length;
}

static int64_t s3c_v4_workspace_decode(
    S3CWorkspace *workspace,
    int64_t (*decoder)(int64_t, const int16_t *, int64_t, int64_t, int16_t *, int64_t),
    int64_t codec_id, const uint8_t *payload, int64_t payload_length,
    int64_t expected_length, uint8_t *output, int64_t output_capacity) {
    if (!s3c_workspace_valid(workspace) || payload_length < 0 ||
        payload_length > workspace->max_block_bytes || expected_length < 0 ||
        expected_length > workspace->max_block_bytes || output_capacity < expected_length ||
        output == NULL || (payload_length > 0 && payload == NULL)) return -1;
    s3c_workspace_expand(workspace, payload, payload_length);
    int64_t length = decoder(codec_id, workspace->expanded, payload_length, expected_length,
        workspace->decoded, expected_length);
    if (length != expected_length) return -3;
    int64_t copied = s3c_copy_trytes(workspace->decoded, length, output);
    return copied < 0 ? copied : length;
}

int64_t s3c_v4_native_workspace_rle_decode(
    void *opaque_workspace, int64_t codec_id, const uint8_t *payload,
    int64_t payload_length, int64_t expected_length,
    uint8_t *output, int64_t output_capacity) {
    return s3c_v4_workspace_decode((S3CWorkspace *)opaque_workspace,
        __s3mod_native_api__s3_native_rle_decode, codec_id, payload, payload_length,
        expected_length, output, output_capacity);
}

int64_t s3c_v4_native_workspace_lz_ext_decode(
    void *opaque_workspace, int64_t codec_id, const uint8_t *payload,
    int64_t payload_length, int64_t expected_length,
    uint8_t *output, int64_t output_capacity) {
    return s3c_v4_workspace_decode((S3CWorkspace *)opaque_workspace,
        __s3mod_native_api__s3_native_lz_ext_decode, codec_id, payload, payload_length,
        expected_length, output, output_capacity);
}

int64_t s3c_v3_native_rle_decode(
    int64_t codec_id, const uint8_t *payload, int64_t payload_length,
    int64_t expected_length, uint8_t *output, int64_t output_capacity) {
    return s3c_decode(__s3mod_native_api__s3_native_rle_decode, codec_id,
        payload, payload_length, expected_length, output, output_capacity);
}

int64_t s3c_v3_native_lz_ext_decode(
    int64_t codec_id, const uint8_t *payload, int64_t payload_length,
    int64_t expected_length, uint8_t *output, int64_t output_capacity) {
    return s3c_decode(__s3mod_native_api__s3_native_lz_ext_decode, codec_id,
        payload, payload_length, expected_length, output, output_capacity);
}
