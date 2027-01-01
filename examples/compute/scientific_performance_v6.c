#define _POSIX_C_SOURCE 200809L

#include "compute_host.h"
#include "scientific_stencil_controls.h"
#include "scientific_stencil_reference.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define VARIANT_COUNT 4U
#define S3_SCENARIO_COUNT (VARIANT_COUNT * 2U)
#define SCENARIO_COUNT (S3_SCENARIO_COUNT + 2U)

typedef int64_t (*compute_entry_fn)(
    const int64_t *, int64_t, int64_t, int64_t, int64_t *, int64_t, int64_t *
);

typedef struct {
    const char *label;
    const char *package_dir;
    const char *entry_symbol;
    void *library;
    compute_entry_fn entry;
    S3ComputeSession *session;
    int64_t *direct_current;
    int64_t *direct_next;
    int64_t *output;
    int direct_active;
    int api_active;
} s3_variant;

typedef struct {
    uint64_t wall_ns;
    uint64_t kernel_ns;
    uint64_t validation_ns;
    uint64_t input_copy_ns;
    uint64_t output_copy_ns;
} run_metrics;

static uint64_t monotonic_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return 0;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000)
        + (uint64_t)value.tv_nsec;
}

static int parse_u64(const char *text, uint64_t *output) {
    if (text == NULL || text[0] == '\0' || text[0] == '-') {
        return -1;
    }
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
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

static void pack_physical(
    const int64_t *logical,
    int64_t *physical,
    size_t width,
    size_t height,
    size_t physical_width,
    size_t physical_count
) {
    memset(physical, 0, physical_count * sizeof(*physical));
    for (size_t row = 0; row < height; ++row) {
        memcpy(physical + (row + 1) * physical_width + 1,
               logical + row * width,
               width * sizeof(*physical));
    }
}

static void strip_physical(
    const int64_t *physical,
    int64_t *logical,
    size_t width,
    size_t height,
    size_t physical_width
) {
    for (size_t row = 0; row < height; ++row) {
        memcpy(logical + row * width,
               physical + (row + 1) * physical_width + 1,
               width * sizeof(*logical));
    }
}

static int open_variant(
    s3_variant *variant,
    const char *label,
    const char *package_dir,
    const char *entry_symbol,
    size_t width,
    size_t height,
    size_t physical_count
) {
    memset(variant, 0, sizeof(*variant));
    variant->label = label;
    variant->package_dir = package_dir;
    variant->entry_symbol = entry_symbol;
    variant->direct_current = calloc(physical_count, sizeof(int64_t));
    variant->direct_next = calloc(physical_count, sizeof(int64_t));
    variant->output = calloc(width * height, sizeof(int64_t));
    if (variant->direct_current == NULL || variant->direct_next == NULL
        || variant->output == NULL) {
        fprintf(stderr, "allocation failed for variant %s\n", label);
        return -1;
    }

    char library_path[PATH_MAX];
    int path_length = snprintf(library_path, sizeof(library_path),
                               "%s/kernel.so", package_dir);
    if (path_length < 0 || (size_t)path_length >= sizeof(library_path)) {
        fprintf(stderr, "package path is too long for variant %s\n", label);
        return -1;
    }
    variant->library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (variant->library == NULL) {
        fprintf(stderr, "direct library load failed for %s: %s\n",
                label, dlerror());
        return -1;
    }
    dlerror();
    variant->entry = (compute_entry_fn)dlsym(variant->library, entry_symbol);
    const char *symbol_error = dlerror();
    if (symbol_error != NULL || variant->entry == NULL) {
        fprintf(stderr, "entry symbol lookup failed for %s: %s\n",
                label, symbol_error == NULL ? "missing symbol" : symbol_error);
        return -1;
    }

    char error[192] = {0};
    uint64_t open_started = monotonic_ns();
    int status = s3_compute_session_open(
        package_dir, "stencil5point", (int64_t)width, (int64_t)height,
        &variant->session, error, sizeof(error)
    );
    uint64_t open_finished = monotonic_ns();
    if (status != S3_COMPUTE_OK) {
        printf("S3_OPEN variant=%s status=FAIL code=%d\n", label, status);
        fprintf(stderr, "session open failed for %s: %s\n", label, error);
        return -1;
    }
    S3ComputeMetrics metrics;
    if (s3_compute_session_get_metrics(variant->session, &metrics) != S3_COMPUTE_OK) {
        fprintf(stderr, "session metrics unavailable for %s\n", label);
        return -1;
    }
    variant->direct_active = 1;
    variant->api_active = 1;
    printf(
        "S3_OPEN variant=%s status=PASS open_wall_ns=%" PRIu64 " "
        "open_ns=%" PRIu64 " verify_ns=%" PRIu64 " library_load_ns=%" PRIu64 "\n",
        label,
        open_finished >= open_started ? open_finished - open_started : 0,
        metrics.open_ns, metrics.package_verify_ns, metrics.library_load_ns
    );
    return 0;
}

static int run_direct(
    s3_variant *variant,
    const int64_t *initial,
    size_t width,
    size_t height,
    size_t physical_width,
    size_t physical_height,
    size_t physical_count,
    uint64_t generations,
    run_metrics *metrics,
    int64_t *output,
    int64_t *failure_code,
    int64_t *trap_flag
) {
    memset(metrics, 0, sizeof(*metrics));
    uint64_t wall_started = monotonic_ns();
    uint64_t copy_started = monotonic_ns();
    pack_physical(initial, variant->direct_current, width, height,
                  physical_width, physical_count);
    memset(variant->direct_next, 0, physical_count * sizeof(int64_t));
    metrics->input_copy_ns = monotonic_ns() - copy_started;

    for (uint64_t generation = 0; generation < generations; ++generation) {
        int64_t trapped = 0;
        uint64_t kernel_started = monotonic_ns();
        int64_t status = variant->entry(
            variant->direct_current,
            (int64_t)physical_count,
            (int64_t)physical_width,
            (int64_t)physical_height,
            variant->direct_next,
            (int64_t)physical_count,
            &trapped
        );
        metrics->kernel_ns += monotonic_ns() - kernel_started;
        if (status != 0 || trapped != 0) {
            *failure_code = status;
            *trap_flag = trapped;
            return -1;
        }
        uint64_t validation_started = monotonic_ns();
        int valid = stencil5point_physical_valid(
            variant->direct_next, physical_width, physical_height
        );
        metrics->validation_ns += monotonic_ns() - validation_started;
        if (!valid) {
            *failure_code = S3_COMPUTE_ERR_KERNEL;
            *trap_flag = 0;
            return -1;
        }
        int64_t *swap = variant->direct_current;
        variant->direct_current = variant->direct_next;
        variant->direct_next = swap;
    }

    uint64_t output_started = monotonic_ns();
    strip_physical(variant->direct_current, output, width, height, physical_width);
    metrics->output_copy_ns = monotonic_ns() - output_started;
    metrics->wall_ns = monotonic_ns() - wall_started;
    (void)physical_height;
    return 0;
}

static int run_api(
    s3_variant *variant,
    const int64_t *initial,
    size_t count,
    uint64_t generations,
    run_metrics *metrics,
    int64_t *output,
    int *failure_code
) {
    memset(metrics, 0, sizeof(*metrics));
    uint64_t started = monotonic_ns();
    int status = s3_compute_session_reset(variant->session, initial, count);
    if (status == S3_COMPUTE_OK) {
        status = s3_compute_session_run(variant->session, generations);
    }
    S3ComputeMetrics api_metrics;
    (void)s3_compute_session_get_metrics(variant->session, &api_metrics);
    metrics->input_copy_ns = api_metrics.last_input_copy_ns;
    metrics->kernel_ns = api_metrics.last_kernel_ns;
    if (status != S3_COMPUTE_OK) {
        *failure_code = status;
        return -1;
    }
    size_t written = 0;
    status = s3_compute_session_copy_state(variant->session, output, count, &written);
    if (status != S3_COMPUTE_OK || written != count) {
        *failure_code = status == S3_COMPUTE_OK ? S3_COMPUTE_ERR_ARGUMENT : status;
        return -1;
    }
    (void)s3_compute_session_get_metrics(variant->session, &api_metrics);
    metrics->output_copy_ns = api_metrics.last_output_copy_ns;
    metrics->wall_ns = monotonic_ns() - started;
    return 0;
}

static int run_c_original(
    const int64_t *initial,
    size_t width,
    size_t height,
    uint64_t generations,
    int64_t *first,
    int64_t *second,
    int64_t *output,
    run_metrics *metrics
) {
    memset(metrics, 0, sizeof(*metrics));
    size_t count = width * height;
    uint64_t started = monotonic_ns();
    uint64_t copy_started = monotonic_ns();
    memcpy(first, initial, count * sizeof(int64_t));
    metrics->input_copy_ns = monotonic_ns() - copy_started;
    int64_t *current = first;
    int64_t *next = second;
    for (uint64_t generation = 0; generation < generations; ++generation) {
        uint64_t kernel_started = monotonic_ns();
        stencil5point_reference_step(current, next, width, height);
        metrics->kernel_ns += monotonic_ns() - kernel_started;
        int64_t *swap = current;
        current = next;
        next = swap;
    }
    uint64_t output_started = monotonic_ns();
    memcpy(output, current, count * sizeof(int64_t));
    metrics->output_copy_ns = monotonic_ns() - output_started;
    metrics->wall_ns = monotonic_ns() - started;
    return 0;
}

static int run_c_physical(
    const int64_t *initial,
    size_t width,
    size_t height,
    size_t physical_width,
    size_t physical_height,
    size_t physical_count,
    uint64_t generations,
    int64_t *first,
    int64_t *second,
    int64_t *output,
    run_metrics *metrics
) {
    memset(metrics, 0, sizeof(*metrics));
    uint64_t started = monotonic_ns();
    uint64_t copy_started = monotonic_ns();
    pack_physical(initial, first, width, height, physical_width, physical_count);
    memset(second, 0, physical_count * sizeof(int64_t));
    metrics->input_copy_ns = monotonic_ns() - copy_started;
    int64_t *current = first;
    int64_t *next = second;
    for (uint64_t generation = 0; generation < generations; ++generation) {
        uint64_t kernel_started = monotonic_ns();
        stencil5point_physical_step(current, next, physical_width, physical_height);
        metrics->kernel_ns += monotonic_ns() - kernel_started;
        uint64_t validation_started = monotonic_ns();
        int valid = stencil5point_physical_valid(next, physical_width, physical_height);
        metrics->validation_ns += monotonic_ns() - validation_started;
        if (!valid) {
            return -1;
        }
        int64_t *swap = current;
        current = next;
        next = swap;
    }
    uint64_t output_started = monotonic_ns();
    strip_physical(current, output, width, height, physical_width);
    metrics->output_copy_ns = monotonic_ns() - output_started;
    metrics->wall_ns = monotonic_ns() - started;
    return 0;
}

static int same_state(const int64_t *left, const int64_t *right, size_t count) {
    return memcmp(left, right, count * sizeof(int64_t)) == 0;
}

static void report_sample(
    const char *kind,
    const char *variant,
    uint64_t sample,
    const run_metrics *metrics
) {
    printf(
        "SAMPLE kind=%s variant=%s index=%" PRIu64 " status=PASS "
        "wall_ns=%" PRIu64 " wrapper_or_kernel_ns=%" PRIu64 " "
        "validation_ns=%" PRIu64 " input_copy_ns=%" PRIu64 " "
        "output_copy_ns=%" PRIu64 "\n",
        kind, variant, sample, metrics->wall_ns, metrics->kernel_ns,
        metrics->validation_ns, metrics->input_copy_ns, metrics->output_copy_ns
    );
}

static void report_failure(
    const char *kind,
    const char *variant,
    uint64_t sample,
    int code,
    int trap
) {
    printf("SAMPLE kind=%s variant=%s index=%" PRIu64
           " status=FAIL code=%d trap=%d\n",
           kind, variant, sample, code, trap);
}

static int perform_variant(
    s3_variant *variant,
    int api_path,
    const int64_t *initial,
    const int64_t *expected,
    size_t width,
    size_t height,
    size_t physical_width,
    size_t physical_height,
    size_t physical_count,
    uint64_t generations,
    uint64_t sample,
    int report
) {
    if (api_path ? !variant->api_active : !variant->direct_active) {
        return 0;
    }
    run_metrics metrics;
    int status;
    int failure_code = 0;
    int64_t trap_flag = 0;
    if (api_path) {
        status = run_api(variant, initial, width * height, generations,
                         &metrics, variant->output, &failure_code);
    } else {
        int64_t *direct_output = variant->output;
        int64_t failure = 0;
        status = run_direct(variant, initial, width, height, physical_width,
                            physical_height, physical_count, generations,
                            &metrics, direct_output, &failure, &trap_flag);
        failure_code = (int)failure;
    }
    if (status != 0) {
        report_failure(api_path ? "api" : "direct", variant->label,
                       sample, failure_code, trap_flag != 0);
        if (api_path) {
            variant->api_active = 0;
        } else {
            variant->direct_active = 0;
        }
        return 0;
    }
    if (!same_state(variant->output, expected, width * height)) {
        fprintf(stderr, "state mismatch for %s (%s), sample=%" PRIu64 "\n",
                variant->label, api_path ? "api" : "direct", sample);
        return -1;
    }
    if (report) {
        report_sample(api_path ? "api" : "direct", variant->label,
                      sample, &metrics);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 14) {
        fprintf(stderr, "usage: %s <o1-package> <o1-entry> <inline-package> "
                "<inline-entry> <o0-package> <o0-entry> <split-package> "
                "<split-entry> <width> <height> <generations> <samples> "
                "<warmups>\n", argv[0]);
        return 2;
    }
    uint64_t width_value = 0;
    uint64_t height_value = 0;
    uint64_t generations = 0;
    uint64_t samples = 0;
    uint64_t warmups = 0;
    if (parse_u64(argv[9], &width_value) != 0
        || parse_u64(argv[10], &height_value) != 0
        || parse_u64(argv[11], &generations) != 0
        || parse_u64(argv[12], &samples) != 0
        || parse_u64(argv[13], &warmups) != 0
        || width_value < 3 || height_value < 3 || generations == 0
        || samples == 0 || samples > 1000 || warmups > 1000
        || width_value > SIZE_MAX - 2 || height_value > SIZE_MAX - 2
        || width_value > INT64_MAX || height_value > INT64_MAX) {
        fprintf(stderr, "invalid dimensions or run parameters\n");
        return 2;
    }
    size_t width = (size_t)width_value;
    size_t height = (size_t)height_value;
    size_t physical_width = width + 2;
    size_t physical_height = height + 2;
    if (physical_width > SIZE_MAX / physical_height) {
        fprintf(stderr, "physical dimensions overflow size_t\n");
        return 2;
    }
    size_t count = width * height;
    size_t physical_count = physical_width * physical_height;
    if (count > SIZE_MAX / sizeof(int64_t)
        || physical_count > SIZE_MAX / sizeof(int64_t)
        || physical_count > INT64_MAX) {
        fprintf(stderr, "buffer dimensions overflow supported sizes\n");
        return 2;
    }

    int64_t *initial = malloc(count * sizeof(int64_t));
    int64_t *expected = malloc(count * sizeof(int64_t));
    int64_t *c_first = malloc(count * sizeof(int64_t));
    int64_t *c_second = malloc(count * sizeof(int64_t));
    int64_t *c_output = malloc(count * sizeof(int64_t));
    int64_t *physical_first = malloc(physical_count * sizeof(int64_t));
    int64_t *physical_second = malloc(physical_count * sizeof(int64_t));
    int64_t *physical_output = malloc(count * sizeof(int64_t));
    if (initial == NULL || expected == NULL || c_first == NULL || c_second == NULL
        || c_output == NULL || physical_first == NULL || physical_second == NULL
        || physical_output == NULL) {
        fprintf(stderr, "benchmark buffer allocation failed\n");
        return 7;
    }
    seed_state(initial, count);
    if (run_c_original(initial, width, height, generations,
                       c_first, c_second, expected, &(run_metrics){0}) != 0) {
        fprintf(stderr, "C reference warmup failed\n");
        return 7;
    }

    s3_variant variants[VARIANT_COUNT];
    const char *labels[VARIANT_COUNT] = {
        "s3_o1", "s3_inline_o1", "s3_o0", "s3_split_boundary_o1"
    };
    const char *packages[VARIANT_COUNT] = {
        argv[1], argv[3], argv[5], argv[7]
    };
    const char *entries[VARIANT_COUNT] = {
        argv[2], argv[4], argv[6], argv[8]
    };
    for (size_t index = 0; index < VARIANT_COUNT; ++index) {
        if (open_variant(&variants[index], labels[index], packages[index],
                         entries[index], width, height, physical_count) != 0) {
            variants[index].direct_active = 0;
            variants[index].api_active = 0;
        }
    }

    printf("GRID width=%zu height=%zu generations=%" PRIu64
           " samples=%" PRIu64 " warmups=%" PRIu64 " "
           "physical_width=%zu physical_height=%zu physical_cells=%zu\n",
           width, height, generations, samples, warmups,
           physical_width, physical_height, physical_count);

    for (uint64_t warmup = 0; warmup < warmups; ++warmup) {
        for (size_t index = 0; index < VARIANT_COUNT; ++index) {
            if (perform_variant(&variants[index], 0, initial, expected,
                               width, height, physical_width, physical_height,
                               physical_count, generations, warmup, 0) != 0
                || perform_variant(&variants[index], 1, initial, expected,
                                   width, height, physical_width, physical_height,
                                   physical_count, generations, warmup, 0) != 0) {
                return 10;
            }
        }
        run_metrics c_metrics;
        if (run_c_original(initial, width, height, generations,
                           c_first, c_second, c_output, &c_metrics) != 0
            || !same_state(c_output, expected, count)
            || run_c_physical(initial, width, height, physical_width,
                              physical_height, physical_count, generations,
                              physical_first, physical_second, physical_output,
                              &c_metrics) != 0
            || !same_state(physical_output, expected, count)) {
            fprintf(stderr, "C warmup parity failure\n");
            return 10;
        }
    }

    for (uint64_t sample = 0; sample < samples; ++sample) {
        for (size_t item = 0; item < SCENARIO_COUNT; ++item) {
            size_t op = (sample & 1U) == 0
                ? item : SCENARIO_COUNT - 1U - item;
            int result = 0;
            if (op < S3_SCENARIO_COUNT) {
                size_t variant_index = op / 2;
                int api_path = (int)(op & 1U);
                result = perform_variant(&variants[variant_index], api_path,
                                         initial, expected, width, height,
                                         physical_width, physical_height,
                                         physical_count, generations, sample, 1);
            } else if (op == S3_SCENARIO_COUNT) {
                run_metrics metrics;
                result = run_c_original(initial, width, height, generations,
                                        c_first, c_second, c_output, &metrics);
                if (result == 0 && !same_state(c_output, expected, count)) {
                    result = -1;
                }
                if (result == 0) {
                    report_sample("c_original", "gcc", sample, &metrics);
                }
            } else {
                run_metrics metrics;
                result = run_c_physical(initial, width, height, physical_width,
                                        physical_height, physical_count,
                                        generations, physical_first,
                                        physical_second, physical_output,
                                        &metrics);
                if (result == 0 && !same_state(physical_output, expected, count)) {
                    result = -1;
                }
                if (result == 0) {
                    report_sample("c_physical", "gcc", sample, &metrics);
                }
            }
            if (result != 0) {
                fprintf(stderr, "state mismatch or execution error at sample=%" PRIu64 "\n", sample);
                return 10;
            }
        }
    }

    struct rusage usage;
    uint64_t peak_rss = getrusage(RUSAGE_SELF, &usage) == 0
        ? (uint64_t)usage.ru_maxrss * 1024U : 0;
    printf("PROCESS peak_rss_bytes=%" PRIu64 " parity=PASS\n", peak_rss);
    for (size_t index = 0; index < VARIANT_COUNT; ++index) {
        if (variants[index].session != NULL) {
            (void)s3_compute_session_close(&variants[index].session);
        }
        if (variants[index].library != NULL) {
            (void)dlclose(variants[index].library);
        }
        free(variants[index].direct_current);
        free(variants[index].direct_next);
        free(variants[index].output);
    }
    free(initial); free(expected); free(c_first); free(c_second); free(c_output);
    free(physical_first); free(physical_second); free(physical_output);
    return 0;
}
