#define _POSIX_C_SOURCE 200809L

#include "compute_host.h"
#include "scientific_stencil_reference.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static uint64_t monotonic_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return 0;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static int parse_u64(const char *text, uint64_t *output) {
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 10);
    if (text[0] == '\0' || end == text || *end != '\0') {
        return -1;
    }
    *output = (uint64_t)value;
    return 0;
}

static void seed_state(int64_t *state, size_t count) {
    for (size_t index = 0; index < count; ++index) {
        state[index] = (int64_t)((index * 37U + 11U) % 256U);
    }
}

static int run_s3(
    S3ComputeSession *session,
    const int64_t *initial,
    size_t count,
    uint64_t generations,
    int64_t *output,
    uint64_t *wall_ns,
    S3ComputeMetrics *metrics
) {
    uint64_t started = monotonic_ns();
    if (s3_compute_session_reset(session, initial, count) != S3_COMPUTE_OK
        || s3_compute_session_run(session, generations) != S3_COMPUTE_OK) {
        return -1;
    }
    size_t written = 0;
    if (s3_compute_session_copy_state(session, output, count, &written) != S3_COMPUTE_OK
        || written != count
        || s3_compute_session_get_metrics(session, metrics) != S3_COMPUTE_OK) {
        return -1;
    }
    uint64_t finished = monotonic_ns();
    *wall_ns = finished >= started ? finished - started : 0;
    return 0;
}

static uint64_t run_c(
    const int64_t *initial,
    size_t width,
    size_t height,
    uint64_t generations,
    int64_t *first,
    int64_t *second,
    int64_t *output
) {
    size_t count = width * height;
    uint64_t started = monotonic_ns();
    memcpy(first, initial, count * sizeof(int64_t));
    int64_t *current = first;
    int64_t *next = second;
    for (uint64_t generation = 0; generation < generations; ++generation) {
        stencil5point_reference_step(current, next, width, height);
        int64_t *swap = current;
        current = next;
        next = swap;
    }
    memcpy(output, current, count * sizeof(int64_t));
    uint64_t finished = monotonic_ns();
    return finished >= started ? finished - started : 0;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s <trusted-package> <width> <height> <generations> <samples> <warmups>\n", argv[0]);
        return 2;
    }
    uint64_t width_u64 = 0;
    uint64_t height_u64 = 0;
    uint64_t generations = 0;
    uint64_t samples = 0;
    uint64_t warmups = 0;
    if (parse_u64(argv[2], &width_u64) != 0
        || parse_u64(argv[3], &height_u64) != 0
        || parse_u64(argv[4], &generations) != 0
        || parse_u64(argv[5], &samples) != 0
        || parse_u64(argv[6], &warmups) != 0
        || width_u64 < 3 || height_u64 < 3 || generations == 0
        || samples == 0 || samples > 1000 || warmups > 1000
        || width_u64 > SIZE_MAX / height_u64
        || width_u64 > INT64_MAX || height_u64 > INT64_MAX) {
        fprintf(stderr, "invalid benchmark dimensions or sample counts\n");
        return 2;
    }
    size_t width = (size_t)width_u64;
    size_t height = (size_t)height_u64;
    size_t count = width * height;
    if (count > SIZE_MAX / sizeof(int64_t)) {
        fprintf(stderr, "benchmark buffers overflow size_t\n");
        return 2;
    }
    int64_t *initial = malloc(count * sizeof(int64_t));
    int64_t *s3_output = malloc(count * sizeof(int64_t));
    int64_t *c_output = malloc(count * sizeof(int64_t));
    int64_t *first = malloc(count * sizeof(int64_t));
    int64_t *second = malloc(count * sizeof(int64_t));
    if (initial == NULL || s3_output == NULL || c_output == NULL
        || first == NULL || second == NULL) {
        free(initial); free(s3_output); free(c_output); free(first); free(second);
        fprintf(stderr, "benchmark buffer allocation failed\n");
        return 7;
    }
    seed_state(initial, count);

    S3ComputeSession *session = NULL;
    char error[192] = {0};
    uint64_t open_started = monotonic_ns();
    int status = s3_compute_session_open(
        argv[1], "stencil5point", (int64_t)width, (int64_t)height,
        &session, error, sizeof(error)
    );
    uint64_t open_finished = monotonic_ns();
    if (status != S3_COMPUTE_OK) {
        fprintf(stderr, "session open failed (%d): %s\n", status, error);
        goto failed;
    }
    S3ComputeMetrics metrics;
    if (s3_compute_session_get_metrics(session, &metrics) != S3_COMPUTE_OK) {
        status = S3_COMPUTE_ERR_ARGUMENT;
        goto failed;
    }
    printf(
        "S3_SESSION width=%zu height=%zu generations=%" PRIu64 " "
        "open_wall_ns=%" PRIu64 " open_ns=%" PRIu64 " "
        "package_verify_ns=%" PRIu64 " library_load_ns=%" PRIu64 " "
        "buffer_bytes=%" PRIu64 " resident_bytes=%" PRIu64 "\n",
        width, height, generations,
        open_finished >= open_started ? open_finished - open_started : 0,
        metrics.open_ns, metrics.package_verify_ns, metrics.library_load_ns,
        ((uint64_t)width + 2) * ((uint64_t)height + 2) * 2 * sizeof(int64_t),
        metrics.resident_bytes
    );

    for (uint64_t warmup = 0; warmup < warmups; ++warmup) {
        uint64_t wall_ns = 0;
        if (run_s3(session, initial, count, generations, s3_output,
                   &wall_ns, &metrics) != 0) {
            (void)s3_compute_session_last_error(session, error, sizeof(error));
            fprintf(stderr, "S3 warmup failed: %s\n", error);
            status = S3_COMPUTE_ERR_KERNEL;
            goto failed;
        }
        (void)run_c(initial, width, height, generations, first, second, c_output);
        if (memcmp(s3_output, c_output, count * sizeof(int64_t)) != 0) {
            fprintf(stderr, "warmup S3/C state mismatch\n");
            status = S3_COMPUTE_ERR_KERNEL;
            goto failed;
        }
    }

    for (uint64_t sample = 0; sample < samples; ++sample) {
        uint64_t s3_wall = 0;
        uint64_t c_wall = 0;
        if ((sample & 1U) == 0) {
            if (run_s3(session, initial, count, generations, s3_output,
                       &s3_wall, &metrics) != 0) {
                status = S3_COMPUTE_ERR_KERNEL;
                goto failed;
            }
            c_wall = run_c(initial, width, height, generations, first, second, c_output);
        } else {
            c_wall = run_c(initial, width, height, generations, first, second, c_output);
            if (run_s3(session, initial, count, generations, s3_output,
                       &s3_wall, &metrics) != 0) {
                status = S3_COMPUTE_ERR_KERNEL;
                goto failed;
            }
        }
        if (memcmp(s3_output, c_output, count * sizeof(int64_t)) != 0) {
            fprintf(stderr, "sample state mismatch at sample=%" PRIu64 "\n", sample);
            status = S3_COMPUTE_ERR_KERNEL;
            goto failed;
        }
        printf(
            "S3_SAMPLE index=%" PRIu64 " order=%s wall_ns=%" PRIu64 " "
            "kernel_ns=%" PRIu64 " input_copy_ns=%" PRIu64 " "
            "output_copy_ns=%" PRIu64 " input_bytes=%" PRIu64 " "
            "output_bytes=%" PRIu64 "\n",
            sample, (sample & 1U) == 0 ? "s3-first" : "c-first", s3_wall,
            metrics.last_kernel_ns, metrics.last_input_copy_ns,
            metrics.last_output_copy_ns,
            (uint64_t)count * sizeof(int64_t),
            (uint64_t)count * sizeof(int64_t)
        );
        printf("C_SAMPLE index=%" PRIu64 " order=%s wall_ns=%" PRIu64 "\n",
               sample, (sample & 1U) == 0 ? "s3-first" : "c-first", c_wall);
    }
    struct rusage usage;
    uint64_t rss_bytes = getrusage(RUSAGE_SELF, &usage) == 0
        ? (uint64_t)usage.ru_maxrss * 1024U : 0;
    printf("S3_PROCESS peak_rss_bytes=%" PRIu64 " parity=PASS\n", rss_bytes);
    status = S3_COMPUTE_OK;

failed:
    if (session != NULL) {
        (void)s3_compute_session_close(&session);
    }
    free(initial); free(s3_output); free(c_output); free(first); free(second);
    return status;
}
