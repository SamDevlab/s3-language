#define _POSIX_C_SOURCE 200809L

#include "compute_host.h"
#include "scientific_stencil_reference.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEMO_GENERATIONS 10

static uint64_t monotonic_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return 0;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static int parse_dimension(const char *text, int64_t *output) {
    char *end = NULL;
    long long value = strtoll(text, &end, 10);
    if (text[0] == '\0' || end == text || *end != '\0' || value <= 0) {
        return -1;
    }
    *output = (int64_t)value;
    return 0;
}

static void seed_state(int64_t *state, size_t count, unsigned pattern) {
    for (size_t index = 0; index < count; ++index) {
        if (pattern == 0) {
            state[index] = (int64_t)((index * 37U + 11U) % 256U);
        } else {
            state[index] = 255 - (int64_t)((index * 19U + 3U) % 256U);
        }
    }
}

static int write_states(const char *path, const int64_t *first,
                        const int64_t *second, size_t count) {
    FILE *stream = fopen(path, "wb");
    if (stream == NULL) {
        return -1;
    }
    size_t first_written = fwrite(first, sizeof(int64_t), count, stream);
    size_t second_written = fwrite(second, sizeof(int64_t), count, stream);
    int close_status = fclose(stream);
    return first_written == count && second_written == count && close_status == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <trusted-package> <width> <height> <output-i64-file>\n", argv[0]);
        return 2;
    }
    int64_t width_i64 = 0;
    int64_t height_i64 = 0;
    if (parse_dimension(argv[2], &width_i64) != 0
        || parse_dimension(argv[3], &height_i64) != 0
        || width_i64 < 3 || height_i64 < 3
        || (uint64_t)width_i64 > SIZE_MAX / (uint64_t)height_i64) {
        fprintf(stderr, "invalid matrix dimensions\n");
        return 2;
    }
    size_t width = (size_t)width_i64;
    size_t height = (size_t)height_i64;
    size_t count = width * height;
    if (count > SIZE_MAX / sizeof(int64_t)) {
        fprintf(stderr, "matrix buffer size overflows size_t\n");
        return 2;
    }

    int64_t *input = malloc(count * sizeof(int64_t));
    int64_t *output = malloc(count * sizeof(int64_t));
    int64_t *expected = malloc(count * sizeof(int64_t));
    int64_t *state_one = malloc(count * sizeof(int64_t));
    if (input == NULL || output == NULL || expected == NULL || state_one == NULL) {
        free(input);
        free(output);
        free(expected);
        free(state_one);
        fprintf(stderr, "host state allocation failed\n");
        return 7;
    }

    S3ComputeSession *session = NULL;
    char error[192] = {0};
    uint64_t open_started = monotonic_ns();
    int status = s3_compute_session_open(
        argv[1], "stencil5point", width_i64, height_i64,
        &session, error, sizeof(error)
    );
    uint64_t open_finished = monotonic_ns();
    if (status != S3_COMPUTE_OK) {
        fprintf(stderr, "session open failed (%d): %s\n", status, error);
        goto failed;
    }

    for (unsigned pattern = 0; pattern < 2; ++pattern) {
        seed_state(input, count, pattern);
        status = s3_compute_session_reset(session, input, count);
        if (status != S3_COMPUTE_OK) {
            fprintf(stderr, "state reset failed (%d)\n", status);
            goto failed;
        }
        status = s3_compute_session_run(session, DEMO_GENERATIONS);
        if (status != S3_COMPUTE_OK) {
            (void)s3_compute_session_last_error(session, error, sizeof(error));
            fprintf(stderr, "kernel execution failed (%d): %s\n", status, error);
            goto failed;
        }
        size_t written = 0;
        status = s3_compute_session_copy_state(session, output, count, &written);
        if (status != S3_COMPUTE_OK || written != count) {
            fprintf(stderr, "state copy failed (%d)\n", status);
            goto failed;
        }
        if (stencil5point_reference_run(input, width, height,
                                        DEMO_GENERATIONS, expected) != 0) {
            fprintf(stderr, "reference calculation failed for host state %u\n", pattern);
            status = S3_COMPUTE_ERR_KERNEL;
            goto failed;
        }
        if (memcmp(output, expected, count * sizeof(int64_t)) != 0) {
            for (size_t index = 0; index < count; ++index) {
                if (output[index] != expected[index]) {
                    fprintf(stderr, "reference mismatch state=%u index=%zu got=%" PRId64
                                    " expected=%" PRId64 "\n",
                            pattern, index, output[index], expected[index]);
                    break;
                }
            }
            fprintf(stderr, "reference parity failed for host state %u\n", pattern);
            status = S3_COMPUTE_ERR_KERNEL;
            goto failed;
        }
        if (pattern == 0) {
            memcpy(state_one, output, count * sizeof(int64_t));
        }
    }

    S3ComputeMetrics metrics;
    status = s3_compute_session_get_metrics(session, &metrics);
    if (status != S3_COMPUTE_OK) {
        fprintf(stderr, "metrics query failed (%d)\n", status);
        goto failed;
    }
    if (write_states(argv[4], state_one, output, count) != 0) {
        fprintf(stderr, "cannot write host output states\n");
        status = S3_COMPUTE_ERR_ARGUMENT;
        goto failed;
    }
    printf(
        "S3_SCIENTIFIC_HOST kernel=stencil5point width=%zu height=%zu "
        "generations=%u resets=%" PRIu64 " runs=%" PRIu64 " "
        "session_open_ns=%" PRIu64 " api_open_ns=%" PRIu64 " "
        "package_verify_ns=%" PRIu64 " library_load_ns=%" PRIu64 " "
        "kernel_ns=%" PRIu64 " input_copy_ns=%" PRIu64 " "
        "output_copy_ns=%" PRIu64 " resident_bytes=%" PRIu64 " "
        "state_bytes=%zu reference_parity=PASS\n",
        width, height, DEMO_GENERATIONS * 2, metrics.reset_calls,
        metrics.run_calls, open_finished >= open_started ? open_finished - open_started : 0,
        metrics.open_ns, metrics.package_verify_ns, metrics.library_load_ns,
        metrics.kernel_ns, metrics.input_copy_ns, metrics.output_copy_ns,
        metrics.resident_bytes, count * sizeof(int64_t) * 2
    );
    status = s3_compute_session_close(&session);
    free(input);
    free(output);
    free(expected);
    free(state_one);
    return status == S3_COMPUTE_OK ? 0 : status;

failed:
    (void)s3_compute_session_close(&session);
    free(input);
    free(output);
    free(expected);
    free(state_one);
    return status == 0 ? 1 : status;
}
