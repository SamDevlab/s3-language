#include "compute_host.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_positive_i64(const char *text, int64_t *value) {
    if (text == NULL || text[0] == '\0' || value == NULL) {
        return 0;
    }
    char *end = NULL;
    long long parsed = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || parsed <= 0) {
        return 0;
    }
    *value = (int64_t)parsed;
    return 1;
}

static void fill_state(const char *kernel, unsigned phase, size_t count,
                       int64_t width, int64_t *state) {
    for (size_t index = 0; index < count; ++index) {
        if (strcmp(kernel, "cyclic_ternary") == 0) {
            state[index] = (int64_t)((index * (phase == 0 ? 5 : 2) + phase + 1) % 3);
        } else if (strcmp(kernel, "rule30") == 0 || strcmp(kernel, "rule110") == 0) {
            state[index] = phase == 0
                ? (index == (size_t)(width / 2) ? 1 : 0)
                : ((index + phase) % 4 == 0 ? 1 : 0);
        } else {
            state[index] = phase == 0
                ? ((index * 7 + 3) % 11 < 4 ? 1 : 0)
                : ((index * 5 + phase) % 13 < 3 ? 1 : 0);
        }
    }
}

static void print_state(const char *label, const int64_t *state, size_t count) {
    printf("%s=", label);
    for (size_t index = 0; index < count; ++index) {
        printf("%s%" PRId64, index == 0 ? "" : ",", state[index]);
    }
    putchar('\n');
}

int main(int argc, char **argv) {
    bool single_run = argc == 7 && strcmp(argv[5], "--single") == 0;
    if (argc != 5 && !single_run) {
        fprintf(stderr, "usage: %s <package-dir> <kernel> <width> <height> [--single generations]\n",
                argv[0]);
        return 2;
    }
    int64_t width = 0;
    int64_t height = 0;
    if (!parse_positive_i64(argv[3], &width)
        || !parse_positive_i64(argv[4], &height)
        || (uint64_t)width > SIZE_MAX / (uint64_t)height) {
        fprintf(stderr, "invalid dimensions\n");
        return 2;
    }
    uint64_t generations = 10;
    if (single_run) {
        char *end = NULL;
        unsigned long long parsed = strtoull(argv[6], &end, 10);
        if (end == argv[6] || *end != '\0' || parsed > UINT64_C(1000000)) {
            fprintf(stderr, "invalid generation count\n");
            return 2;
        }
        generations = (uint64_t)parsed;
    }
    size_t count = (size_t)((uint64_t)width * (uint64_t)height);
    int64_t *input = calloc(count, sizeof(*input));
    int64_t *output = calloc(count, sizeof(*output));
    if (input == NULL || output == NULL) {
        fprintf(stderr, "host buffer allocation failed\n");
        free(input);
        free(output);
        return 3;
    }

    S3ComputeSession *session = NULL;
    char error[192] = {0};
    int status = s3_compute_session_open(
        argv[1], argv[2], width, height, &session, error, sizeof(error)
    );
    if (status != S3_COMPUTE_OK) {
        fprintf(stderr, "open failed (%d): %s\n", status, error);
        free(input);
        free(output);
        return status;
    }

    size_t written = 0;
    unsigned run_count = single_run ? 1U : 2U;
    for (unsigned phase = 0; phase < run_count; ++phase) {
        fill_state(argv[2], phase, count, width, input);
        status = s3_compute_session_reset(session, input, count);
        if (status == S3_COMPUTE_OK) {
            status = s3_compute_session_run(session, generations);
        }
        if (status == S3_COMPUTE_OK) {
            status = s3_compute_session_copy_state(session, output, count, &written);
        }
        if (status != S3_COMPUTE_OK || written != count) {
            (void)s3_compute_session_last_error(session, error, sizeof(error));
            fprintf(stderr, "execution failed (%d): %s\n", status, error);
            (void)s3_compute_session_close(&session);
            free(input);
            free(output);
            return status == S3_COMPUTE_OK ? 4 : status;
        }
        print_state(phase == 0 ? "STATE1" : "STATE2", output, count);
    }

    S3ComputeMetrics metrics;
    status = s3_compute_session_get_metrics(session, &metrics);
    if (status != S3_COMPUTE_OK) {
        (void)s3_compute_session_close(&session);
        free(input);
        free(output);
        return status;
    }
    printf("HOST_METRICS open_ns=%" PRIu64 " package_verify_ns=%" PRIu64
           " library_load_ns=%" PRIu64 " input_copy_ns=%" PRIu64
           " kernel_ns=%" PRIu64 " output_copy_ns=%" PRIu64
           " last_input_copy_ns=%" PRIu64 " last_kernel_ns=%" PRIu64
           " last_output_copy_ns=%" PRIu64 " last_run_generations=%" PRIu64
           " run_calls=%" PRIu64 " generations=%" PRIu64
           " reset_calls=%" PRIu64 " copy_calls=%" PRIu64
           " input_bytes=%" PRIu64 " output_bytes=%" PRIu64
           " resident_bytes=%" PRIu64 "\n",
           metrics.open_ns, metrics.package_verify_ns, metrics.library_load_ns,
           metrics.input_copy_ns, metrics.kernel_ns, metrics.output_copy_ns,
           metrics.last_input_copy_ns, metrics.last_kernel_ns,
           metrics.last_output_copy_ns, metrics.last_run_generations,
           metrics.run_calls, metrics.generations, metrics.reset_calls,
           metrics.copy_calls, metrics.input_bytes_copied,
           metrics.output_bytes_copied, metrics.resident_bytes);
    status = s3_compute_session_close(&session);
    if (status == S3_COMPUTE_OK) {
        status = s3_compute_session_close(&session);
    }
    free(input);
    free(output);
    return status;
}
