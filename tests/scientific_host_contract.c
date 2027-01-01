#include "compute_host.h"

#include <stdint.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    int64_t initial[12] = {0};
    int64_t invalid[12] = {0};
    int64_t output[12] = {0};
    size_t written = 0;
    S3ComputeSession *session = NULL;
    char error[192] = {0};
    int status = s3_compute_session_open(
        argv[1], "stencil5point", 4, 3,
        &session, error, sizeof(error)
    );
    if (status != S3_COMPUTE_OK) {
        fprintf(stderr, "open failed (%d): %s\n", status, error);
        return status;
    }
    invalid[0] = 256;
    if (s3_compute_session_reset(session, initial, 11) != S3_COMPUTE_ERR_LIMIT
        || s3_compute_session_reset(session, invalid, 12) != S3_COMPUTE_ERR_ARGUMENT
        || s3_compute_session_reset(session, initial, 12) != S3_COMPUTE_OK
        || s3_compute_session_run(session, 1) != S3_COMPUTE_OK
        || s3_compute_session_copy_state(session, output, 11, &written)
            != S3_COMPUTE_ERR_LIMIT
        || written != 12) {
        (void)s3_compute_session_close(&session);
        fprintf(stderr, "scientific host buffer contract failed\n");
        return 1;
    }
    for (size_t index = 0; index < 12; ++index) {
        if (output[index] < 0 || output[index] > 255) {
            (void)s3_compute_session_close(&session);
            fprintf(stderr, "output outside 0..255 at index %zu\n", index);
            return 1;
        }
    }
    if (s3_compute_session_close(&session) != S3_COMPUTE_OK || session != NULL
        || s3_compute_session_close(&session) != S3_COMPUTE_OK) {
        fprintf(stderr, "session close contract failed\n");
        return 1;
    }
    puts("SCIENTIFIC_HOST_CONTRACT=PASS domain=0..255 dimensions=4x3");
    return 0;
}
