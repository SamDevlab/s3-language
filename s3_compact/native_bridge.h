#ifndef S3_COMPACT_V3_NATIVE_BRIDGE_H
#define S3_COMPACT_V3_NATIVE_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S3C_V3_NATIVE_MAX_BLOCK_BYTES 1048576
#define S3C_V3_NATIVE_INVALID_ARGUMENT -1
#define S3C_V3_NATIVE_ALLOCATION_FAILURE -2
#define S3C_V3_NATIVE_CODEC_FAILURE -3

/* Encoders return packet length; packet[0] is codec ID, followed by payload. */
int64_t s3c_v3_native_rle_encode(
    const uint8_t *input,
    int64_t input_length,
    uint8_t *output,
    int64_t output_capacity);

int64_t s3c_v3_native_lz_ext_encode(
    const uint8_t *input,
    int64_t input_length,
    uint8_t *output,
    int64_t output_capacity,
    int64_t window_size,
    int64_t chain_limit);

/* Decoders return decoded length; negative values are the status codes above. */
int64_t s3c_v3_native_rle_decode(
    int64_t codec_id,
    const uint8_t *payload,
    int64_t payload_length,
    int64_t expected_length,
    uint8_t *output,
    int64_t output_capacity);

int64_t s3c_v3_native_lz_ext_decode(
    int64_t codec_id,
    const uint8_t *payload,
    int64_t payload_length,
    int64_t expected_length,
    uint8_t *output,
    int64_t output_capacity);

/* V4 reusable workspace API. One workspace is serialized by the Python engine. */
void *s3c_v4_native_workspace_create(int64_t max_block_bytes);
void s3c_v4_native_workspace_destroy(void *workspace);
int64_t s3c_v4_native_workspace_rle_encode(
    void *workspace, const uint8_t *input, int64_t input_length,
    uint8_t *output, int64_t output_capacity);
int64_t s3c_v4_native_workspace_lz_ext_encode(
    void *workspace, const uint8_t *input, int64_t input_length,
    uint8_t *output, int64_t output_capacity,
    int64_t window_size, int64_t chain_limit);
int64_t s3c_v4_native_workspace_rle_decode(
    void *workspace, int64_t codec_id, const uint8_t *payload,
    int64_t payload_length, int64_t expected_length,
    uint8_t *output, int64_t output_capacity);
int64_t s3c_v4_native_workspace_lz_ext_decode(
    void *workspace, int64_t codec_id, const uint8_t *payload,
    int64_t payload_length, int64_t expected_length,
    uint8_t *output, int64_t output_capacity);

#ifdef __cplusplus
}
#endif

#endif
