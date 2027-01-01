#include "compute_host.h"

#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t open_fd_count(void) {
    DIR *directory = opendir("/proc/self/fd");
    if (directory == NULL) {
        return 0;
    }
    size_t count = 0;
    struct dirent *entry;
    while ((entry = readdir(directory)) != NULL) {
        if (entry->d_name[0] != '.') {
            ++count;
        }
    }
    closedir(directory);
    return count;
}

static int expect(int condition, const char *message) {
    if (condition) {
        return 0;
    }
    fprintf(stderr, "contract failure: %s\n", message);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        return 2;
    }
    char error[192] = {0};
    S3ComputeSession *session = NULL;
    if (expect(s3_compute_session_open(argv[1], "highlife", 12, 8,
                                      &session, error, sizeof(error))
                   == S3_COMPUTE_ERR_PACKAGE,
               "explicit kernel selection rejects a different package")
        || expect(session == NULL, "failed open leaves the output handle null")) {
        return 1;
    }
    if (expect(s3_compute_session_open(argv[1], "conway", INT64_MAX, 2,
                                       &session, error, sizeof(error))
                   == S3_COMPUTE_ERR_LIMIT,
               "reject overflowing grid dimensions")
        || expect(session == NULL, "overflow leaves the session null")) {
        return 1;
    }
    if (expect(s3_compute_session_open(argv[1], "conway", 12, 8,
                                       &session, error, sizeof(error)) == 0,
               "open Conway package") || session == NULL) {
        fprintf(stderr, "open: %s\n", error);
        return 1;
    }
    S3ComputeSession *original_session = session;
    if (expect(s3_compute_session_open(argv[1], "conway", 12, 8,
                                       &session, error, sizeof(error))
                   == S3_COMPUTE_ERR_ARGUMENT,
               "reject overwriting an active session handle")
        || expect(session == original_session,
                  "failed open preserves the caller's active handle")) {
        (void)s3_compute_session_close(&session);
        return 1;
    }

    int64_t invalid_length[3] = {0, 1, 0};
    if (expect(s3_compute_session_reset(session, invalid_length, 3)
                   == S3_COMPUTE_ERR_LIMIT,
               "reject input length mismatch")) {
        return 1;
    }
    int64_t invalid_state[96] = {0};
    invalid_state[5] = 2;
    if (expect(s3_compute_session_reset(session, invalid_state, 96)
                   == S3_COMPUTE_ERR_ARGUMENT,
               "reject binary state outside the domain")) {
        return 1;
    }
    if (expect(s3_compute_session_run(session, UINT64_C(1000001))
                   == S3_COMPUTE_ERR_LIMIT,
               "enforce per-call generation cap")) {
        return 1;
    }

    int64_t input[96] = {0};
    int64_t output[96] = {0};
    input[1 * 12 + 1] = 1;
    input[1 * 12 + 2] = 1;
    input[2 * 12 + 1] = 1;
    input[2 * 12 + 2] = 1;
    if (expect(s3_compute_session_reset(session, input, 96) == 0,
               "accept valid external state")
        || expect(s3_compute_session_run(session, 10) == 0,
                  "run repeated generations")
        || expect(s3_compute_session_copy_state(session, output, 95,
                                                (size_t[1]){0})
                      == S3_COMPUTE_ERR_LIMIT,
                  "reject insufficient output capacity")) {
        return 1;
    }
    size_t written = 0;
    if (expect(s3_compute_session_copy_state(session, output, 96, &written) == 0,
               "copy final state")
        || expect(written == 96, "report copied element count")
        || expect(memcmp(input, output, sizeof(input)) == 0,
                  "stable block survives ten generations")) {
        return 1;
    }
    written = 0;
    if (expect(s3_compute_session_copy_state(session, output, 96,
                                              (size_t *)&output[0])
                   == S3_COMPUTE_ERR_ARGUMENT,
               "reject aliased output and length buffers")) {
        return 1;
    }
    char last_error[192];
    if (expect(s3_compute_session_last_error(session, last_error,
                                              sizeof(last_error))
                   == S3_COMPUTE_ERR_ARGUMENT,
               "retain deterministic error for host inspection")) {
        return 1;
    }
    S3ComputeMetrics metrics;
    if (expect(s3_compute_session_get_metrics(session, &metrics) == 0,
               "read session metrics")
        || expect(metrics.generations == 10 && metrics.run_calls == 1,
                  "count successful work only")) {
        return 1;
    }
    if (expect(s3_compute_session_close(&session) == 0,
               "release active session")
        || expect(session == NULL, "close invalidates the caller handle")
        || expect(s3_compute_session_close(&session) == 0,
                  "close is idempotent")) {
        return 1;
    }

    S3ComputeSession *first = NULL;
    S3ComputeSession *second = NULL;
    if (expect(s3_compute_session_open(argv[1], "conway", 12, 8,
                                       &first, error, sizeof(error)) == 0,
               "open first independent session")
        || expect(s3_compute_session_open(argv[2], "highlife", 12, 8,
                                          &second, error, sizeof(error)) == 0,
                  "open second independent session")) {
        (void)s3_compute_session_close(&first);
        (void)s3_compute_session_close(&second);
        return 1;
    }
    int64_t empty[96] = {0};
    if (expect(s3_compute_session_reset(first, input, 96) == 0,
               "reset first independent session")
        || expect(s3_compute_session_reset(second, empty, 96) == 0,
                  "reset second independent session")
        || expect(s3_compute_session_run(first, 1) == 0,
                  "run first independent session")
        || expect(s3_compute_session_run(second, 2) == 0,
                  "run second independent session")) {
        (void)s3_compute_session_close(&first);
        (void)s3_compute_session_close(&second);
        return 1;
    }
    if (expect(s3_compute_session_get_metrics(first, &metrics) == 0
                   && metrics.generations == 1,
               "first handle keeps its own generation state")
        || expect(s3_compute_session_get_metrics(second, &metrics) == 0
                      && metrics.generations == 2,
                  "second handle keeps its own generation state")) {
        (void)s3_compute_session_close(&first);
        (void)s3_compute_session_close(&second);
        return 1;
    }
    (void)s3_compute_session_close(&first);
    (void)s3_compute_session_close(&second);

    if (s3_compute_session_open(argv[4], "cyclic_ternary", 12, 8,
                                &session, error, sizeof(error)) != 0) {
        fprintf(stderr, "cyclic package open failed: %s\n", error);
        return 1;
    }
    int64_t ternary[96] = {0};
    ternary[0] = 3;
    if (expect(s3_compute_session_reset(session, ternary, 96)
                   == S3_COMPUTE_ERR_ARGUMENT,
               "reject ternary state outside 0..2")) {
        (void)s3_compute_session_close(&session);
        return 1;
    }
    for (size_t index = 0; index < 96; ++index) {
        ternary[index] = (int64_t)(index % 3);
    }
    if (expect(s3_compute_session_reset(session, ternary, 96) == 0,
               "accept ternary external input")
        || expect(s3_compute_session_run(session, 1) == 0,
                  "execute cyclic ternary kernel")
        || expect(s3_compute_session_copy_state(session, output, 96, &written) == 0,
                  "copy ternary result")) {
        (void)s3_compute_session_close(&session);
        return 1;
    }
    for (size_t index = 0; index < 96; ++index) {
        if (expect(output[index] >= 0 && output[index] <= 2,
                   "preserve ternary output domain")) {
            (void)s3_compute_session_close(&session);
            return 1;
        }
    }
    (void)s3_compute_session_close(&session);

    size_t fds_before = open_fd_count();
    for (unsigned iteration = 0; iteration < 64; ++iteration) {
        if (s3_compute_session_open(argv[1], "conway", 12, 8,
                                    &session, error, sizeof(error)) != 0
            || s3_compute_session_close(&session) != 0) {
            fprintf(stderr, "repeated lifecycle failed: %s\n", error);
            return 1;
        }
    }
    size_t fds_after = open_fd_count();
    if (expect(fds_after <= fds_before, "repeated open/close releases descriptors")) {
        return 1;
    }

    if (s3_compute_session_open(argv[3], "conway", 12, 8,
                                &session, error, sizeof(error)) != 0) {
        fprintf(stderr, "trap package open failed: %s\n", error);
        return 1;
    }
    if (s3_compute_session_reset(session, empty, 96) != 0
        || s3_compute_session_run(session, 1) != S3_COMPUTE_ERR_TRAP
        || s3_compute_session_run(session, 1) != S3_COMPUTE_ERR_TRAP
        || s3_compute_session_last_error(session, error, sizeof(error))
               != S3_COMPUTE_ERR_TRAP
        || strstr(error, "checked S3 runtime trap") == NULL) {
        fprintf(stderr, "repeated checked trap recovery failed: %s\n", error);
        (void)s3_compute_session_close(&session);
        return 1;
    }
    if (s3_compute_session_close(&session) != 0) {
        return 1;
    }
    puts("HOST_API_CONTRACT=PASS sessions=64 generations=14 traps=2");
    return 0;
}
