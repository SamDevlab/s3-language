#ifndef S3_COMPUTE_HOST_H
#define S3_COMPUTE_HOST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S3_COMPUTE_HOST_API_VERSION 1

typedef struct S3ComputeSession S3ComputeSession;

typedef struct {
    uint64_t open_ns;
    uint64_t package_verify_ns;
    uint64_t library_load_ns;
    uint64_t input_copy_ns;
    uint64_t kernel_ns;
    uint64_t output_copy_ns;
    uint64_t last_input_copy_ns;
    uint64_t last_kernel_ns;
    uint64_t last_output_copy_ns;
    uint64_t last_run_generations;
    uint64_t run_calls;
    uint64_t generations;
    uint64_t reset_calls;
    uint64_t copy_calls;
    uint64_t input_bytes_copied;
    uint64_t output_bytes_copied;
    uint64_t resident_bytes;
} S3ComputeMetrics;

enum {
    S3_COMPUTE_OK = 0,
    S3_COMPUTE_ERR_ARGUMENT = 2,
    S3_COMPUTE_ERR_PACKAGE = 3,
    S3_COMPUTE_ERR_ARCHITECTURE = 4,
    S3_COMPUTE_ERR_INTEGRITY = 5,
    S3_COMPUTE_ERR_ABI = 6,
    S3_COMPUTE_ERR_LIMIT = 7,
    S3_COMPUTE_ERR_LOAD = 8,
    S3_COMPUTE_ERR_TRAP = 9,
    S3_COMPUTE_ERR_KERNEL = 10,
    S3_COMPUTE_ERR_RELEASE = 11
};

#if defined(__GNUC__)
#define S3_COMPUTE_HOST_EXPORT __attribute__((visibility("default")))
#else
#define S3_COMPUTE_HOST_EXPORT
#endif

/*
 * Open only trusted packages. The caller chooses an expected kernel name and
 * dimensions explicitly. On failure, `error` receives a short diagnostic.
 * The output must point to a null session pointer.
 */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_open(
    const char *package_dir,
    const char *expected_kernel,
    int64_t width,
    int64_t height,
    S3ComputeSession **out_session,
    char *error,
    size_t error_capacity
);

/*
 * Reset copies caller-owned i64 values into session-owned reusable buffers.
 * The input must be readable for element_count values until the call returns.
 */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_reset(
    S3ComputeSession *session,
    const int64_t *state,
    size_t element_count
);

/* Run up to 1,000,000 generations per call; zero generations is a no-op. */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_run(
    S3ComputeSession *session,
    uint64_t generations
);

/*
 * Copy the logical state (without Rule 30/110 halo) to caller-owned memory.
 * Destination capacity is measured in i64 elements. `written` must not overlap
 * the destination or session storage.
 */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_copy_state(
    S3ComputeSession *session,
    int64_t *destination,
    size_t capacity,
    size_t *written
);

S3_COMPUTE_HOST_EXPORT int s3_compute_session_get_metrics(
    S3ComputeSession *session,
    S3ComputeMetrics *out_metrics
);

/* Copy the latest session diagnostic. The call always NUL-terminates if cap>0. */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_last_error(
    S3ComputeSession *session,
    char *destination,
    size_t capacity
);

/*
 * Idempotent; releases buffers, file descriptors and the loaded library.
 * A session is single-threaded. Close sets the caller's pointer to null.
 */
S3_COMPUTE_HOST_EXPORT int s3_compute_session_close(
    S3ComputeSession **session
);

#ifdef __cplusplus
}
#endif

#endif
