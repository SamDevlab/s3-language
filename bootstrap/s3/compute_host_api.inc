/* Public host API compiled from this loader translation unit so it shares the
 * V3 package parser, ABI declarations, hashing and checked kernel entry. */
struct S3ComputeSession {
    int directory_fd;
    int library_fd;
    void *library_handle;
    s3_kernel_entry entry;
    manifest_fields manifest;
    uint64_t width;
    uint64_t height;
    uint64_t logical_count;
    uint64_t physical_width;
    uint64_t physical_height;
    uint64_t physical_count;
    uint64_t halo_cells;
    uint64_t halo_rows;
    int64_t domain_min;
    int64_t domain_max;
    int64_t *current;
    int64_t *next;
    S3ComputeMetrics metrics;
    int last_status;
    char last_error[192];
};

static void api_set_error(char *destination, size_t capacity,
                          const char *message) {
    if (destination != NULL && capacity > 0) {
        (void)snprintf(destination, capacity, "%s", message);
        destination[capacity - 1] = '\0';
    }
}

static void api_session_error(S3ComputeSession *session, int status,
                              const char *message) {
    session->last_status = status;
    api_set_error(session->last_error, sizeof(session->last_error), message);
}

static void api_session_clear_error(S3ComputeSession *session) {
    session->last_status = S3_COMPUTE_OK;
    session->last_error[0] = '\0';
}

static bool api_ranges_overlap(const void *left, size_t left_size,
                               const void *right, size_t right_size) {
    if (left == NULL || right == NULL || left_size == 0 || right_size == 0) {
        return false;
    }
    uintptr_t left_address = (uintptr_t)left;
    uintptr_t right_address = (uintptr_t)right;
    return left_address <= right_address
        ? right_address - left_address < left_size
        : left_address - right_address < right_size;
}

static void api_add_metric(uint64_t *metric, uint64_t amount) {
    *metric = *metric > UINT64_MAX - amount ? UINT64_MAX : *metric + amount;
}

static int api_verify_file(
    int directory_fd,
    const char *filename,
    const char *expected_hash,
    const char *message,
    char *error,
    size_t error_capacity
) {
    int fd = openat(directory_fd, filename, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        api_set_error(error, error_capacity, message);
        return S3_COMPUTE_ERR_INTEGRITY;
    }
    struct stat metadata;
    char actual_hash[65];
    bool valid = fstat(fd, &metadata) == 0 && S_ISREG(metadata.st_mode)
        && metadata.st_size > 0
        && sha256_file_descriptor(fd, actual_hash) == 0
        && strcmp(actual_hash, expected_hash) == 0;
    close(fd);
    if (!valid) {
        api_set_error(error, error_capacity, message);
        return S3_COMPUTE_ERR_INTEGRITY;
    }
    return S3_COMPUTE_OK;
}

static int api_release_resources(S3ComputeSession *session) {
    int status = S3_COMPUTE_OK;
    if (session->library_handle != NULL && dlclose(session->library_handle) != 0) {
        status = S3_COMPUTE_ERR_RELEASE;
    }
    session->library_handle = NULL;
    session->entry = NULL;
    if (session->library_fd >= 0) {
        close(session->library_fd);
        session->library_fd = -1;
    }
    if (session->directory_fd >= 0) {
        close(session->directory_fd);
        session->directory_fd = -1;
    }
    free(session->current);
    free(session->next);
    session->current = NULL;
    session->next = NULL;
    return status;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_open(
    const char *package_dir,
    const char *expected_kernel,
    int64_t width,
    int64_t height,
    S3ComputeSession **out_session,
    char *error,
    size_t error_capacity
) {
    if (out_session == NULL || (error_capacity > 0 && error == NULL)) {
        api_set_error(error, error_capacity, "invalid output or error buffer");
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    if (*out_session != NULL) {
        api_set_error(error, error_capacity, "output session must be null");
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    *out_session = NULL;
    if (package_dir == NULL || package_dir[0] == '\0' || expected_kernel == NULL
        || !valid_kernel_name(expected_kernel) || width <= 0 || height <= 0) {
        api_set_error(error, error_capacity,
                      "package, supported kernel and positive dimensions are required");
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    uint64_t started = monotonic_ns();
    S3ComputeSession *session = calloc(1, sizeof(*session));
    if (session == NULL) {
        api_set_error(error, error_capacity, "session allocation failed");
        return S3_COMPUTE_ERR_LIMIT;
    }
    session->directory_fd = -1;
    session->library_fd = -1;
    uint64_t verify_started = monotonic_ns();
    int status = S3_COMPUTE_OK;

    session->directory_fd = open(
        package_dir,
        O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW
    );
    if (session->directory_fd < 0) {
        api_set_error(error, error_capacity, "cannot open package directory");
        status = S3_COMPUTE_ERR_PACKAGE;
        goto failed;
    }
    if (parse_manifest(session->directory_fd, &session->manifest) != 0) {
        api_set_error(error, error_capacity, "invalid or incomplete manifest");
        status = S3_COMPUTE_ERR_PACKAGE;
        goto failed;
    }
    if (!valid_build_metadata(&session->manifest)
        || strcmp(session->manifest.value[FIELD_LIBRARY], LIBRARY_NAME) != 0
        || strcmp(session->manifest.value[FIELD_LOADER], LOADER_NAME) != 0
        || strcmp(session->manifest.value[FIELD_KERNEL], expected_kernel) != 0
        || !valid_identifier(session->manifest.value[FIELD_KERNEL_SYMBOL])
        || !valid_identifier(session->manifest.value[FIELD_ENTRY_SYMBOL])
        || !valid_sha256(session->manifest.value[FIELD_SOURCE_SHA256])
        || !valid_sha256(session->manifest.value[FIELD_LIBRARY_SHA256])
        || !valid_sha256(session->manifest.value[FIELD_LOADER_SHA256])) {
        api_set_error(error, error_capacity,
                      "manifest is invalid or does not match selected kernel");
        status = S3_COMPUTE_ERR_PACKAGE;
        goto failed;
    }
    if (strcmp(session->manifest.value[FIELD_ARCH], "x86_64-linux-gnu") != 0) {
        api_set_error(error, error_capacity, "package architecture is incompatible");
        status = S3_COMPUTE_ERR_ARCHITECTURE;
        goto failed;
    }
#if !defined(__linux__) || !defined(__x86_64__)
    api_set_error(error, error_capacity, "host API requires Linux x86-64");
    status = S3_COMPUTE_ERR_ARCHITECTURE;
    goto failed;
#endif
    if (strcmp(session->manifest.value[FIELD_ABI], "s3-compute/1.0") != 0
        || strcmp(session->manifest.value[FIELD_WRAPPER_ABI],
                  "s3-compute-grid-i64/1") != 0) {
        api_set_error(error, error_capacity, "package ABI version is incompatible");
        status = S3_COMPUTE_ERR_ABI;
        goto failed;
    }
    uint64_t instruction_limit = 0;
    uint64_t max_cells = 0;
    uint64_t domain_min = 0;
    uint64_t domain_max = 0;
    if (!parse_u64(session->manifest.value[FIELD_INSTRUCTION_LIMIT], &instruction_limit)
        || instruction_limit == 0 || instruction_limit > V1_MAX_INSTRUCTIONS
        || !parse_u64(session->manifest.value[FIELD_MAX_CELLS], &max_cells)
        || max_cells == 0 || max_cells > V1_MAX_CELLS
        || !parse_u64(session->manifest.value[FIELD_HALO_CELLS], &session->halo_cells)
        || session->halo_cells > 1
        || !parse_u64(session->manifest.value[FIELD_HALO_ROWS], &session->halo_rows)
        || session->halo_rows > 1
        || !parse_u64(session->manifest.value[FIELD_DOMAIN_MIN], &domain_min)
        || !parse_u64(session->manifest.value[FIELD_DOMAIN_MAX], &domain_max)
        || domain_min > domain_max || domain_max > INT64_MAX) {
        api_set_error(error, error_capacity, "manifest execution limits are invalid");
        status = S3_COMPUTE_ERR_PACKAGE;
        goto failed;
    }
    bool line_kernel = strcmp(expected_kernel, "rule30") == 0
        || strcmp(expected_kernel, "rule110") == 0;
    bool stencil_kernel = strcmp(expected_kernel, "stencil5point") == 0;
    bool ternary_kernel = strcmp(expected_kernel, "cyclic_ternary") == 0;
    bool supported_kernel = line_kernel
        || strcmp(expected_kernel, "conway") == 0
        || strcmp(expected_kernel, "highlife") == 0
        || ternary_kernel || stencil_kernel;
    bool shape_valid = line_kernel
        ? session->halo_cells == 1 && session->halo_rows == 0 && height == 1
            && domain_min == 0 && domain_max == 1
        : stencil_kernel
            ? session->halo_cells == 1 && session->halo_rows == 1
                && domain_min == 0 && domain_max == 255
            : session->halo_cells == 0 && session->halo_rows == 0
                && domain_min == 0 && domain_max == (ternary_kernel ? 2U : 1U);
    if (!supported_kernel || !shape_valid) {
        api_set_error(error, error_capacity, "kernel shape or halo is unsupported");
        status = S3_COMPUTE_ERR_PACKAGE;
        goto failed;
    }
    if ((uint64_t)width > (uint64_t)INT64_MAX - session->halo_cells * 2
        || (uint64_t)height > (uint64_t)INT64_MAX - session->halo_rows * 2) {
        api_set_error(error, error_capacity, "physical dimensions overflow the i64 ABI");
        status = S3_COMPUTE_ERR_LIMIT;
        goto failed;
    }
    session->width = (uint64_t)width;
    session->height = (uint64_t)height;
    session->physical_width = session->width + session->halo_cells * 2;
    session->physical_height = session->height + session->halo_rows * 2;
    if (session->width > (uint64_t)INT64_MAX / session->height
        || session->physical_width > (uint64_t)INT64_MAX / session->physical_height) {
        api_set_error(error, error_capacity, "grid dimensions overflow the i64 ABI");
        status = S3_COMPUTE_ERR_LIMIT;
        goto failed;
    }
    session->logical_count = session->width * session->height;
    session->physical_count = session->physical_width * session->physical_height;
    session->domain_min = (int64_t)domain_min;
    session->domain_max = (int64_t)domain_max;
    if (session->logical_count > max_cells || session->physical_count > max_cells
        || session->physical_count > SIZE_MAX / sizeof(int64_t)) {
        api_set_error(error, error_capacity, "grid exceeds the package cell limit");
        status = S3_COMPUTE_ERR_LIMIT;
        goto failed;
    }
    status = api_verify_file(
        session->directory_fd,
        LOADER_NAME,
        session->manifest.value[FIELD_LOADER_SHA256],
        "loader integrity check failed",
        error,
        error_capacity
    );
    if (status != S3_COMPUTE_OK) {
        goto failed;
    }
    session->library_fd = openat(
        session->directory_fd,
        LIBRARY_NAME,
        O_RDONLY | O_CLOEXEC | O_NOFOLLOW
    );
    if (session->library_fd < 0) {
        api_set_error(error, error_capacity, "cannot open packaged kernel library");
        status = S3_COMPUTE_ERR_INTEGRITY;
        goto failed;
    }
    struct stat library_metadata;
    char library_hash[65];
    if (fstat(session->library_fd, &library_metadata) != 0
        || !S_ISREG(library_metadata.st_mode) || library_metadata.st_size <= 0
        || sha256_file_descriptor(session->library_fd, library_hash) != 0
        || strcmp(library_hash, session->manifest.value[FIELD_LIBRARY_SHA256]) != 0) {
        api_set_error(error, error_capacity, "kernel library integrity check failed");
        status = S3_COMPUTE_ERR_INTEGRITY;
        goto failed;
    }
    uint64_t verify_finished = monotonic_ns();
    session->metrics.package_verify_ns = verify_finished >= verify_started
        ? verify_finished - verify_started : 0;

    uint64_t load_started = monotonic_ns();
    char library_path[64];
    int path_length = snprintf(library_path, sizeof(library_path),
                               "/proc/self/fd/%d", session->library_fd);
    if (path_length < 0 || (size_t)path_length >= sizeof(library_path)) {
        api_set_error(error, error_capacity, "kernel library path is too long");
        status = S3_COMPUTE_ERR_LOAD;
        goto failed;
    }
    session->library_handle = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (session->library_handle == NULL) {
        api_set_error(error, error_capacity, "dlopen failed for packaged kernel");
        status = S3_COMPUTE_ERR_LOAD;
        goto failed;
    }
    (void)dlerror();
    if (dlsym(session->library_handle,
              session->manifest.value[FIELD_KERNEL_SYMBOL]) == NULL
        || dlerror() != NULL) {
        api_set_error(error, error_capacity, "kernel symbol is missing");
        status = S3_COMPUTE_ERR_LOAD;
        goto failed;
    }
    (void)dlerror();
    void *entry_address = dlsym(
        session->library_handle,
        session->manifest.value[FIELD_ENTRY_SYMBOL]
    );
    const char *symbol_error = dlerror();
    if (entry_address == NULL || symbol_error != NULL) {
        api_set_error(error, error_capacity, "ABI entry symbol is missing");
        status = S3_COMPUTE_ERR_LOAD;
        goto failed;
    }
    memcpy(&session->entry, &entry_address, sizeof(session->entry));
    uint64_t load_finished = monotonic_ns();
    session->metrics.library_load_ns = load_finished >= load_started
        ? load_finished - load_started : 0;

    size_t buffer_bytes = (size_t)session->physical_count * sizeof(int64_t);
    session->current = calloc(1, buffer_bytes);
    session->next = calloc(1, buffer_bytes);
    if (session->current == NULL || session->next == NULL) {
        api_set_error(error, error_capacity, "session buffer allocation failed");
        status = S3_COMPUTE_ERR_LIMIT;
        goto failed;
    }
    uint64_t finished = monotonic_ns();
    session->metrics.open_ns = finished >= started ? finished - started : 0;
    api_session_clear_error(session);
    *out_session = session;
    if (error != NULL && error_capacity > 0) {
        error[0] = '\0';
    }
    return S3_COMPUTE_OK;

failed:
    (void)api_release_resources(session);
    free(session);
    return status;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_reset(
    S3ComputeSession *session,
    const int64_t *state,
    size_t element_count
) {
    if (session == NULL || state == NULL) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    api_session_clear_error(session);
    session->metrics.last_input_copy_ns = 0;
    size_t logical_bytes = (size_t)session->logical_count * sizeof(int64_t);
    size_t physical_bytes = (size_t)session->physical_count * sizeof(int64_t);
    if (element_count != session->logical_count) {
        api_session_error(session, S3_COMPUTE_ERR_LIMIT,
                          "input length does not match grid dimensions");
        return session->last_status;
    }
    if (api_ranges_overlap(state, logical_bytes, session, sizeof(*session))
        || api_ranges_overlap(state, logical_bytes, session->current, physical_bytes)
        || api_ranges_overlap(state, logical_bytes, session->next, physical_bytes)) {
        api_session_error(session, S3_COMPUTE_ERR_ARGUMENT,
                          "input buffer aliases session-owned memory");
        return session->last_status;
    }
    uint64_t started = monotonic_ns();
    for (size_t index = 0; index < element_count; ++index) {
        bool valid = state[index] >= session->domain_min
            && state[index] <= session->domain_max;
        if (!valid) {
            api_session_error(session, S3_COMPUTE_ERR_ARGUMENT,
                              "input contains a value outside the kernel state domain");
            return session->last_status;
        }
    }
    memset(session->current, 0, physical_bytes);
    memset(session->next, 0, physical_bytes);
    for (uint64_t row = 0; row < session->height; ++row) {
        memcpy(session->current + (row + session->halo_rows) * session->physical_width
                   + session->halo_cells,
               state + row * session->width,
               (size_t)session->width * sizeof(int64_t));
    }
    uint64_t finished = monotonic_ns();
    api_add_metric(&session->metrics.input_copy_ns,
                   finished >= started ? finished - started : 0);
    session->metrics.last_input_copy_ns = finished >= started ? finished - started : 0;
    api_add_metric(&session->metrics.input_bytes_copied, (uint64_t)logical_bytes);
    api_add_metric(&session->metrics.reset_calls, 1);
    return S3_COMPUTE_OK;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_run(
    S3ComputeSession *session,
    uint64_t generations
) {
    if (session == NULL) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    api_session_clear_error(session);
    session->metrics.last_kernel_ns = 0;
    session->metrics.last_run_generations = 0;
    if (generations > MAX_GENERATIONS) {
        api_session_error(session, S3_COMPUTE_ERR_LIMIT,
                          "generation count exceeds per-call limit");
        return session->last_status;
    }
    api_add_metric(&session->metrics.run_calls, 1);
    uint64_t started = monotonic_ns();
    size_t physical_bytes = (size_t)session->physical_count * sizeof(int64_t);
    for (uint64_t generation = 0; generation < generations; ++generation) {
        int64_t trap_flag = 0;
        int64_t status = session->entry(
            session->current,
            (int64_t)session->physical_count,
            (int64_t)session->physical_width,
            (int64_t)session->physical_height,
            session->next,
            (int64_t)session->physical_count,
            &trap_flag
        );
        if (trap_flag != 0) {
            memset(session->next, 0, physical_bytes);
            char message[128];
            (void)snprintf(message, sizeof(message),
                           "checked S3 runtime trap at generation %" PRIu64,
                           generation);
            api_session_error(session, S3_COMPUTE_ERR_TRAP, message);
            break;
        }
        if (status != 0) {
            memset(session->next, 0, physical_bytes);
            char message[128];
            (void)snprintf(message, sizeof(message),
                           "kernel returned nonzero status %" PRId64, status);
            api_session_error(session, S3_COMPUTE_ERR_KERNEL, message);
            break;
        }
        bool valid_output = true;
        for (uint64_t index = 0; index < session->physical_count; ++index) {
            int64_t value = session->next[index];
            if (value < session->domain_min || value > session->domain_max) {
                valid_output = false;
                break;
            }
        }
        if (!valid_output) {
            memset(session->next, 0, physical_bytes);
            api_session_error(session, S3_COMPUTE_ERR_KERNEL,
                              "kernel output contains a value outside its state domain");
            break;
        }
        int64_t *swap = session->current;
        session->current = session->next;
        session->next = swap;
        api_add_metric(&session->metrics.generations, 1);
        api_add_metric(&session->metrics.last_run_generations, 1);
    }
    uint64_t finished = monotonic_ns();
    uint64_t elapsed = finished >= started ? finished - started : 0;
    api_add_metric(&session->metrics.kernel_ns, elapsed);
    session->metrics.last_kernel_ns = elapsed;
    return session->last_status;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_copy_state(
    S3ComputeSession *session,
    int64_t *destination,
    size_t capacity,
    size_t *written
) {
    if (session == NULL || written == NULL) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    api_session_clear_error(session);
    session->metrics.last_output_copy_ns = 0;
    size_t required = (size_t)session->logical_count;
    size_t required_bytes = required * sizeof(int64_t);
    size_t physical_bytes = (size_t)session->physical_count * sizeof(int64_t);
    if (api_ranges_overlap(written, sizeof(*written), session, sizeof(*session))
        || api_ranges_overlap(written, sizeof(*written), session->current, physical_bytes)
        || api_ranges_overlap(written, sizeof(*written), session->next, physical_bytes)
        || (destination != NULL
            && (api_ranges_overlap(destination, required_bytes, session, sizeof(*session))
                || api_ranges_overlap(destination, required_bytes, session->current, physical_bytes)
                || api_ranges_overlap(destination, required_bytes, session->next, physical_bytes)
                || api_ranges_overlap(destination, required_bytes, written, sizeof(*written))))) {
        api_session_error(session, S3_COMPUTE_ERR_ARGUMENT,
                          "output buffers alias session-owned memory or each other");
        return session->last_status;
    }
    *written = required;
    if (destination == NULL || capacity < required) {
        api_session_error(session, S3_COMPUTE_ERR_LIMIT,
                          "output capacity is smaller than the logical state");
        return session->last_status;
    }
    uint64_t started = monotonic_ns();
    for (uint64_t row = 0; row < session->height; ++row) {
        memcpy(destination + row * session->width,
               session->current + (row + session->halo_rows) * session->physical_width
                   + session->halo_cells,
               (size_t)session->width * sizeof(int64_t));
    }
    uint64_t finished = monotonic_ns();
    api_add_metric(&session->metrics.output_copy_ns,
                   finished >= started ? finished - started : 0);
    session->metrics.last_output_copy_ns = finished >= started ? finished - started : 0;
    api_add_metric(&session->metrics.output_bytes_copied,
                   (uint64_t)required_bytes);
    api_add_metric(&session->metrics.copy_calls, 1);
    return S3_COMPUTE_OK;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_get_metrics(
    S3ComputeSession *session,
    S3ComputeMetrics *out_metrics
) {
    if (session == NULL || out_metrics == NULL
        || api_ranges_overlap(out_metrics, sizeof(*out_metrics), session, sizeof(*session))
        || api_ranges_overlap(out_metrics, sizeof(*out_metrics), session->current,
                              (size_t)session->physical_count * sizeof(int64_t))
        || api_ranges_overlap(out_metrics, sizeof(*out_metrics), session->next,
                              (size_t)session->physical_count * sizeof(int64_t))) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    *out_metrics = session->metrics;
    out_metrics->resident_bytes = current_resident_bytes();
    return S3_COMPUTE_OK;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_last_error(
    S3ComputeSession *session,
    char *destination,
    size_t capacity
) {
    if (session == NULL || destination == NULL || capacity == 0
        || api_ranges_overlap(destination, capacity, session, sizeof(*session))
        || api_ranges_overlap(destination, capacity, session->current,
                              (size_t)session->physical_count * sizeof(int64_t))
        || api_ranges_overlap(destination, capacity, session->next,
                              (size_t)session->physical_count * sizeof(int64_t))) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    api_set_error(destination, capacity, session->last_error);
    return session->last_status;
}

S3_COMPUTE_HOST_EXPORT int s3_compute_session_close(
    S3ComputeSession **session_pointer
) {
    if (session_pointer == NULL) {
        return S3_COMPUTE_ERR_ARGUMENT;
    }
    if (*session_pointer == NULL) {
        return S3_COMPUTE_OK;
    }
    S3ComputeSession *session = *session_pointer;
    *session_pointer = NULL;
    int status = api_release_resources(session);
    memset(session, 0, sizeof(*session));
    free(session);
    return status;
}
