#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "compute_host.h"

#define MANIFEST_NAME "manifest.s3"
#define LIBRARY_NAME "kernel.so"
#define LOADER_NAME "s3-loader"
#define MANIFEST_LIMIT 4096
#define MAX_GENERATIONS UINT64_C(1000000)
#define V1_MAX_INSTRUCTIONS UINT64_C(100000000)
#define V1_MAX_CELLS UINT64_C(16777216)
#define MANIFEST_FIELD_COUNT 21

enum {
    FIELD_FORMAT,
    FIELD_ABI,
    FIELD_WRAPPER_ABI,
    FIELD_ARCH,
    FIELD_KERNEL,
    FIELD_KERNEL_SYMBOL,
    FIELD_ENTRY_SYMBOL,
    FIELD_INSTRUCTION_LIMIT,
    FIELD_MAX_CELLS,
    FIELD_HALO_CELLS,
    FIELD_SOURCE_SHA256,
    FIELD_LIBRARY,
    FIELD_LIBRARY_SHA256,
    FIELD_LOADER,
    FIELD_LOADER_SHA256,
    FIELD_HALO_ROWS,
    FIELD_DOMAIN_MIN,
    FIELD_DOMAIN_MAX,
    FIELD_INSTRUCTION_BUDGET_MODE,
    FIELD_SELECTIVE_HP_COST_MODEL,
    FIELD_OPTIMIZATION
};

typedef struct {
    uint32_t state[8];
    uint64_t bit_length;
    uint8_t data[64];
    size_t data_length;
} sha256_context;

typedef struct {
    char value[MANIFEST_FIELD_COUNT][256];
} manifest_fields;

typedef int64_t (*s3_kernel_entry)(
    const int64_t *,
    int64_t,
    int64_t,
    int64_t,
    int64_t *,
    int64_t,
    int64_t *
);

_Static_assert(sizeof(s3_kernel_entry) == sizeof(void *),
    "Linux x86-64 dlsym function pointers must match object pointers");

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static uint32_t rotate_right(uint32_t value, uint32_t amount) {
    return (value >> amount) | (value << (32U - amount));
}

static void sha256_transform(sha256_context *context, const uint8_t block[64]) {
    uint32_t words[64];
    for (size_t i = 0; i < 16; ++i) {
        size_t offset = i * 4;
        words[i] = ((uint32_t)block[offset] << 24)
            | ((uint32_t)block[offset + 1] << 16)
            | ((uint32_t)block[offset + 2] << 8)
            | (uint32_t)block[offset + 3];
    }
    for (size_t i = 16; i < 64; ++i) {
        uint32_t s0 = rotate_right(words[i - 15], 7)
            ^ rotate_right(words[i - 15], 18)
            ^ (words[i - 15] >> 3);
        uint32_t s1 = rotate_right(words[i - 2], 17)
            ^ rotate_right(words[i - 2], 19)
            ^ (words[i - 2] >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    uint32_t a = context->state[0];
    uint32_t b = context->state[1];
    uint32_t c = context->state[2];
    uint32_t d = context->state[3];
    uint32_t e = context->state[4];
    uint32_t f = context->state[5];
    uint32_t g = context->state[6];
    uint32_t h = context->state[7];

    for (size_t i = 0; i < 64; ++i) {
        uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11)
            ^ rotate_right(e, 25);
        uint32_t choice = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + sum1 + choice + SHA256_K[i] + words[i];
        uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13)
            ^ rotate_right(a, 22);
        uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = sum0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    context->state[0] += a;
    context->state[1] += b;
    context->state[2] += c;
    context->state[3] += d;
    context->state[4] += e;
    context->state[5] += f;
    context->state[6] += g;
    context->state[7] += h;
}

static void sha256_init(sha256_context *context) {
    static const uint32_t initial[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    memcpy(context->state, initial, sizeof(initial));
    context->bit_length = 0;
    context->data_length = 0;
}

static void sha256_update(sha256_context *context, const uint8_t *data, size_t length) {
    for (size_t i = 0; i < length; ++i) {
        context->data[context->data_length++] = data[i];
        if (context->data_length == sizeof(context->data)) {
            sha256_transform(context, context->data);
            context->bit_length += 512;
            context->data_length = 0;
        }
    }
}

static void sha256_final(sha256_context *context, uint8_t digest[32]) {
    size_t i = context->data_length;
    uint64_t total_bits = context->bit_length + (uint64_t)context->data_length * 8;
    context->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) {
            context->data[i++] = 0;
        }
        sha256_transform(context, context->data);
        i = 0;
    }
    while (i < 56) {
        context->data[i++] = 0;
    }
    for (size_t j = 0; j < 8; ++j) {
        context->data[63 - j] = (uint8_t)(total_bits >> (j * 8));
    }
    sha256_transform(context, context->data);
    for (size_t j = 0; j < 8; ++j) {
        digest[j * 4] = (uint8_t)(context->state[j] >> 24);
        digest[j * 4 + 1] = (uint8_t)(context->state[j] >> 16);
        digest[j * 4 + 2] = (uint8_t)(context->state[j] >> 8);
        digest[j * 4 + 3] = (uint8_t)context->state[j];
    }
}

static void digest_to_hex(const uint8_t digest[32], char output[65]) {
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        output[i * 2] = digits[digest[i] >> 4];
        output[i * 2 + 1] = digits[digest[i] & 0x0fU];
    }
    output[64] = '\0';
}

static int sha256_file_descriptor(int fd, char output[65]) {
    sha256_context context;
    uint8_t buffer[8192];
    uint8_t digest[32];
    if (lseek(fd, 0, SEEK_SET) < 0) {
        return -1;
    }
    sha256_init(&context);
    while (true) {
        ssize_t count = read(fd, buffer, sizeof(buffer));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count < 0) {
            return -1;
        }
        if (count == 0) {
            break;
        }
        sha256_update(&context, buffer, (size_t)count);
    }
    sha256_final(&context, digest);
    digest_to_hex(digest, output);
    return lseek(fd, 0, SEEK_SET) < 0 ? -1 : 0;
}

static int field_index(const char *key) {
    static const char *keys[MANIFEST_FIELD_COUNT] = {
        "format", "abi", "wrapper_abi", "arch", "kernel",
        "kernel_symbol", "entry_symbol", "instruction_limit",
        "max_cells", "halo_cells", "source_sha256", "library", "library_sha256",
        "loader", "loader_sha256", "halo_rows", "domain_min", "domain_max",
        "instruction_budget_mode", "selective_hp_cost_model", "optimization"
    };
    for (int i = 0; i < MANIFEST_FIELD_COUNT; ++i) {
        if (strcmp(key, keys[i]) == 0) {
            return i;
        }
    }
    return -1;
}

static int parse_manifest(int directory_fd, manifest_fields *manifest) {
    int fd = openat(directory_fd, MANIFEST_NAME, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return -1;
    }
    struct stat metadata;
    if (fstat(fd, &metadata) != 0 || !S_ISREG(metadata.st_mode)
        || metadata.st_size <= 0 || metadata.st_size > MANIFEST_LIMIT) {
        close(fd);
        return -1;
    }

    char data[MANIFEST_LIMIT + 1];
    size_t used = 0;
    while (used < (size_t)metadata.st_size) {
        ssize_t count = read(fd, data + used, (size_t)metadata.st_size - used);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            close(fd);
            return -1;
        }
        used += (size_t)count;
    }
    close(fd);
    if (used == 0 || data[used - 1] != '\n') {
        return -1;
    }
    data[used] = '\0';
    memset(manifest, 0, sizeof(*manifest));

    uint32_t seen = 0;
    char *line = data;
    char *limit = data + used;
    while (line < limit) {
        char *end = memchr(line, '\n', (size_t)(limit - line));
        if (end == NULL || end == line) {
            return -1;
        }
        *end = '\0';
        char *separator = strchr(line, '=');
        if (separator == NULL || separator == line || separator[1] == '\0') {
            return -1;
        }
        *separator = '\0';
        int index = field_index(line);
        if (index < 0 || (seen & (UINT32_C(1) << index)) != 0) {
            return -1;
        }
        const char *value = separator + 1;
        size_t value_length = strlen(value);
        if (value_length == 0 || value_length >= sizeof(manifest->value[index])) {
            return -1;
        }
        memcpy(manifest->value[index], value, value_length + 1);
        seen |= UINT32_C(1) << index;
        line = end + 1;
    }
    uint32_t required = (UINT32_C(1) << FIELD_HALO_ROWS) - 1;
    uint32_t domain_mask = (UINT32_C(1) << FIELD_DOMAIN_MIN)
        | (UINT32_C(1) << FIELD_DOMAIN_MAX);
    if ((seen & required) != required
        || ((seen & domain_mask) != 0 && (seen & domain_mask) != domain_mask)) {
        return -1;
    }
    if ((seen & (UINT32_C(1) << FIELD_HALO_ROWS)) == 0) {
        memcpy(manifest->value[FIELD_HALO_ROWS], "0", 2);
    }
    if ((seen & domain_mask) == 0) {
        memcpy(manifest->value[FIELD_DOMAIN_MIN], "0", 2);
        const char *maximum = strcmp(manifest->value[FIELD_KERNEL], "cyclic_ternary") == 0
            ? "2" : "1";
        memcpy(manifest->value[FIELD_DOMAIN_MAX], maximum, 2);
    }
    uint32_t build_metadata =
        (UINT32_C(1) << FIELD_INSTRUCTION_BUDGET_MODE)
        | (UINT32_C(1) << FIELD_SELECTIVE_HP_COST_MODEL)
        | (UINT32_C(1) << FIELD_OPTIMIZATION);
    if (strcmp(manifest->value[FIELD_FORMAT], "s3-native-package/1") == 0) {
        if ((seen & build_metadata) != 0) {
            return -1;
        }
        memcpy(manifest->value[FIELD_INSTRUCTION_BUDGET_MODE], "unknown", 8);
        memcpy(manifest->value[FIELD_SELECTIVE_HP_COST_MODEL], "unknown", 8);
        memcpy(manifest->value[FIELD_OPTIMIZATION], "unknown", 8);
    } else if (strcmp(manifest->value[FIELD_FORMAT], "s3-native-package/2") == 0) {
        if ((seen & build_metadata) != build_metadata) {
            return -1;
        }
    } else {
        return -1;
    }
    return 0;
}

static bool valid_identifier(const char *value) {
    if (!(value[0] == '_' || (value[0] >= 'A' && value[0] <= 'Z')
        || (value[0] >= 'a' && value[0] <= 'z'))) {
        return false;
    }
    for (size_t i = 1; value[i] != '\0'; ++i) {
        char c = value[i];
        if (!(c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9'))) {
            return false;
        }
    }
    return true;
}

static bool valid_build_metadata(const manifest_fields *manifest) {
    const char *format = manifest->value[FIELD_FORMAT];
    if (strcmp(format, "s3-native-package/1") == 0) {
        return strcmp(manifest->value[FIELD_INSTRUCTION_BUDGET_MODE], "unknown") == 0
            && strcmp(manifest->value[FIELD_SELECTIVE_HP_COST_MODEL], "unknown") == 0
            && strcmp(manifest->value[FIELD_OPTIMIZATION], "unknown") == 0;
    }
    const char *mode = manifest->value[FIELD_INSTRUCTION_BUDGET_MODE];
    bool valid_mode = strcmp(mode, "per-instruction") == 0
        || strcmp(mode, "exact-segment") == 0
        || strcmp(mode, "loop-hybrid") == 0;
    bool valid_selective = strcmp(
        manifest->value[FIELD_SELECTIVE_HP_COST_MODEL], "0") == 0
        || strcmp(manifest->value[FIELD_SELECTIVE_HP_COST_MODEL], "1") == 0;
    bool valid_optimization = strcmp(manifest->value[FIELD_OPTIMIZATION], "O0") == 0
        || strcmp(manifest->value[FIELD_OPTIMIZATION], "O1") == 0;
    return strcmp(format, "s3-native-package/2") == 0
        && valid_mode && valid_selective && valid_optimization;
}

static bool valid_kernel_name(const char *value) {
    if (!(value[0] >= 'a' && value[0] <= 'z')) {
        return false;
    }
    for (size_t i = 1; value[i] != '\0'; ++i) {
        char c = value[i];
        if (!(c == '_' || c == '-' || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9'))) {
            return false;
        }
    }
    return true;
}

static bool valid_sha256(const char *value) {
    if (strlen(value) != 64) {
        return false;
    }
    for (size_t i = 0; i < 64; ++i) {
        char c = value[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

static bool parse_u64(const char *text, uint64_t *value) {
    if (text[0] == '\0') {
        return false;
    }
    uint64_t result = 0;
    for (size_t i = 0; text[i] != '\0'; ++i) {
        if (text[i] < '0' || text[i] > '9') {
            return false;
        }
        uint64_t digit = (uint64_t)(text[i] - '0');
        if (result > (UINT64_MAX - digit) / 10) {
            return false;
        }
        result = result * 10 + digit;
    }
    *value = result;
    return true;
}

static uint64_t current_resident_bytes(void) {
    int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    char data[128];
    ssize_t count;
    do {
        count = read(fd, data, sizeof(data) - 1);
    } while (count < 0 && errno == EINTR);
    close(fd);
    if (count <= 0 || (size_t)count >= sizeof(data) - 1) {
        return 0;
    }
    data[count] = '\0';
    char *cursor = data;
    while (*cursor != '\0' && *cursor != ' ' && *cursor != '\n') {
        ++cursor;
    }
    while (*cursor == ' ') {
        ++cursor;
    }
    char *resident_start = cursor;
    while (*cursor >= '0' && *cursor <= '9') {
        ++cursor;
    }
    if (cursor == resident_start) {
        return 0;
    }
    char separator = *cursor;
    *cursor = '\0';
    uint64_t resident_pages = 0;
    bool parsed = parse_u64(resident_start, &resident_pages);
    *cursor = separator;
    long page_size = sysconf(_SC_PAGESIZE);
    if (!parsed || page_size <= 0
        || resident_pages > UINT64_MAX / (uint64_t)page_size) {
        return 0;
    }
    return resident_pages * (uint64_t)page_size;
}

static uint64_t monotonic_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return 0;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000)
        + (uint64_t)value.tv_nsec;
}

#ifndef S3_COMPUTE_HOST_API_LIBRARY
static void seed_state(
    const char *kernel,
    int64_t *buffer,
    uint64_t logical_width,
    uint64_t height,
    uint64_t physical_width,
    uint64_t halo_cells,
    uint64_t halo_rows
) {
    uint64_t logical_count = logical_width * height;
    for (uint64_t index = 0; index < logical_count; ++index) {
        uint64_t row = index / logical_width;
        uint64_t column = index % logical_width;
        uint64_t physical_index = (row + halo_rows) * physical_width
            + column + halo_cells;
        if (strcmp(kernel, "conway") == 0 || strcmp(kernel, "highlife") == 0) {
            buffer[physical_index] = ((index * UINT64_C(7) + 3) % 11) < 4 ? 1 : 0;
        } else if (strcmp(kernel, "rule30") == 0 || strcmp(kernel, "rule110") == 0) {
            buffer[physical_index] = column == logical_width / 2 ? 1 : 0;
        } else if (strcmp(kernel, "cyclic_ternary") == 0) {
            buffer[physical_index] = (int64_t)((index * UINT64_C(5) + 1) % 3);
        } else {
            buffer[physical_index] = (int64_t)((index * UINT64_C(37) + 11) % 256);
        }
    }
}

static int hash_logical_state(
    const int64_t *state,
    uint64_t logical_width,
    uint64_t height,
    uint64_t physical_width,
    uint64_t halo_cells,
    uint64_t halo_rows,
    char output[65]
) {
    sha256_context context;
    uint8_t digest[32];
    sha256_init(&context);
    for (uint64_t row = 0; row < height; ++row) {
        const int64_t *logical_row = state + (row + halo_rows) * physical_width + halo_cells;
        sha256_update(
            &context,
            (const uint8_t *)logical_row,
            (size_t)logical_width * sizeof(int64_t)
        );
    }
    sha256_final(&context, digest);
    digest_to_hex(digest, output);
    return 0;
}

static int report_error(int code, const char *message) {
    fprintf(stderr, "S3_ERROR code=%d message=%s\n", code, message);
    return code;
}

static void usage(const char *program) {
    fprintf(stderr, "usage: %s <package-dir> <width> <height> <generations>\n", program);
}

int main(int argc, char **argv) {
    uint64_t process_start = monotonic_ns();
    int result = 0;
    int directory_fd = -1;
    int library_fd = -1;
    int executable_fd = -1;
    void *library_handle = NULL;
    int64_t *current = NULL;
    int64_t *next = NULL;
    s3_kernel_entry entry = NULL;
    char state_sha256[65] = {0};
    manifest_fields manifest;
    uint64_t package_verify_ns = 0;
    uint64_t library_load_ns = 0;
    uint64_t kernel_total_ns = 0;
    uint64_t main_setup_ns = 0;
    uint64_t resident_bytes = 0;
    uint64_t physical_width = 0;
    uint64_t physical_height = 0;
    uint64_t physical_count = 0;
    uint64_t logical_count = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    uint64_t generations = 0;
    uint64_t halo_cells = 0;
    uint64_t halo_rows = 0;
    uint64_t domain_min = 0;
    uint64_t domain_max = 0;
    uint64_t max_cells = 0;
    uint64_t instruction_limit = 0;
    uint64_t process_ready = 0;
    uint64_t kernel_started = 0;

    if (process_start == 0) {
        return report_error(2, "monotonic clock unavailable");
    }
    if (argc != 5) {
        usage(argv[0]);
        return report_error(2, "expected package-dir, width, height, generations");
    }
    uint64_t arguments_done = monotonic_ns();
    main_setup_ns = arguments_done >= process_start ? arguments_done - process_start : 0;

    if (!parse_u64(argv[2], &width) || !parse_u64(argv[3], &height)
        || !parse_u64(argv[4], &generations) || width == 0 || height == 0
        || width > INT64_MAX || height > INT64_MAX || generations > MAX_GENERATIONS) {
        return report_error(2, "invalid dimensions or generation count");
    }

    uint64_t verify_started = monotonic_ns();
    directory_fd = open(argv[1], O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (directory_fd < 0) {
        result = report_error(3, "cannot open package directory");
        goto cleanup;
    }
    if (parse_manifest(directory_fd, &manifest) != 0) {
        result = report_error(3, "invalid or incomplete manifest");
        goto cleanup;
    }
    if (!valid_build_metadata(&manifest)
        || strcmp(manifest.value[FIELD_LIBRARY], LIBRARY_NAME) != 0
        || strcmp(manifest.value[FIELD_LOADER], LOADER_NAME) != 0
        || !valid_kernel_name(manifest.value[FIELD_KERNEL])
        || !valid_identifier(manifest.value[FIELD_KERNEL_SYMBOL])
        || !valid_identifier(manifest.value[FIELD_ENTRY_SYMBOL])
        || !valid_sha256(manifest.value[FIELD_SOURCE_SHA256])
        || !valid_sha256(manifest.value[FIELD_LIBRARY_SHA256])
        || !valid_sha256(manifest.value[FIELD_LOADER_SHA256])) {
        result = report_error(3, "manifest contains an unsupported field value");
        goto cleanup;
    }
    if (strcmp(manifest.value[FIELD_ARCH], "x86_64-linux-gnu") != 0) {
        result = report_error(4, "package architecture is incompatible");
        goto cleanup;
    }
#if !defined(__linux__) || !defined(__x86_64__)
    result = report_error(4, "loader requires Linux x86-64");
    goto cleanup;
#endif
    if (strcmp(manifest.value[FIELD_ABI], "s3-compute/1.0") != 0
        || strcmp(manifest.value[FIELD_WRAPPER_ABI], "s3-compute-grid-i64/1") != 0) {
        result = report_error(6, "package ABI version is incompatible");
        goto cleanup;
    }
    if (!parse_u64(manifest.value[FIELD_INSTRUCTION_LIMIT], &instruction_limit)
        || instruction_limit == 0 || instruction_limit > V1_MAX_INSTRUCTIONS
        || !parse_u64(manifest.value[FIELD_MAX_CELLS], &max_cells)
        || max_cells == 0 || max_cells > V1_MAX_CELLS
        || !parse_u64(manifest.value[FIELD_HALO_CELLS], &halo_cells)
        || halo_cells > 1
        || !parse_u64(manifest.value[FIELD_HALO_ROWS], &halo_rows)
        || halo_rows > 1
        || !parse_u64(manifest.value[FIELD_DOMAIN_MIN], &domain_min)
        || !parse_u64(manifest.value[FIELD_DOMAIN_MAX], &domain_max)
        || domain_min > domain_max || domain_max > INT64_MAX) {
        result = report_error(3, "manifest execution limits are invalid");
        goto cleanup;
    }
    bool line_kernel = strcmp(manifest.value[FIELD_KERNEL], "rule30") == 0
        || strcmp(manifest.value[FIELD_KERNEL], "rule110") == 0;
    bool stencil_kernel = strcmp(manifest.value[FIELD_KERNEL], "stencil5point") == 0;
    bool ternary_kernel = strcmp(manifest.value[FIELD_KERNEL], "cyclic_ternary") == 0;
    bool supported_kernel = line_kernel
        || strcmp(manifest.value[FIELD_KERNEL], "conway") == 0
        || strcmp(manifest.value[FIELD_KERNEL], "highlife") == 0
        || ternary_kernel || stencil_kernel;
    bool shape_valid = line_kernel
        ? halo_cells == 1 && halo_rows == 0 && height == 1
            && domain_min == 0 && domain_max == 1
        : stencil_kernel
            ? halo_cells == 1 && halo_rows == 1
                && domain_min == 0 && domain_max == 255
            : halo_cells == 0 && halo_rows == 0
                && domain_min == 0 && domain_max == (ternary_kernel ? 2U : 1U);
    if (!supported_kernel || !shape_valid) {
        result = report_error(3, "kernel shape or halo is unsupported");
        goto cleanup;
    }
    if (width > INT64_MAX - halo_cells * 2
        || height > INT64_MAX - halo_rows * 2) {
        result = report_error(7, "physical dimensions overflow the i64 ABI");
        goto cleanup;
    }
    physical_width = width + halo_cells * 2;
    physical_height = height + halo_rows * 2;
    if (width > INT64_MAX / height
        || physical_width > INT64_MAX / physical_height) {
        result = report_error(7, "grid dimensions overflow the i64 ABI");
        goto cleanup;
    }
    logical_count = width * height;
    physical_count = physical_width * physical_height;
    if (logical_count > max_cells || physical_count > max_cells
        || physical_count > SIZE_MAX / sizeof(int64_t)) {
        result = report_error(7, "grid exceeds the package cell limit");
        goto cleanup;
    }

    executable_fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
    if (executable_fd < 0) {
        result = report_error(5, "cannot verify loader integrity via /proc/self/exe");
        goto cleanup;
    }
    char loader_hash[65];
    if (sha256_file_descriptor(executable_fd, loader_hash) != 0
        || strcmp(loader_hash, manifest.value[FIELD_LOADER_SHA256]) != 0) {
        result = report_error(5, "loader integrity check failed");
        goto cleanup;
    }
    close(executable_fd);
    executable_fd = -1;

    library_fd = openat(directory_fd, LIBRARY_NAME, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (library_fd < 0) {
        result = report_error(5, "cannot open packaged kernel library");
        goto cleanup;
    }
    struct stat library_metadata;
    if (fstat(library_fd, &library_metadata) != 0 || !S_ISREG(library_metadata.st_mode)
        || library_metadata.st_size <= 0) {
        result = report_error(5, "kernel library is not a regular file");
        goto cleanup;
    }
    char library_hash[65];
    if (sha256_file_descriptor(library_fd, library_hash) != 0
        || strcmp(library_hash, manifest.value[FIELD_LIBRARY_SHA256]) != 0) {
        result = report_error(5, "kernel library integrity check failed");
        goto cleanup;
    }
    uint64_t verify_finished = monotonic_ns();
    package_verify_ns = verify_finished >= verify_started
        ? verify_finished - verify_started : 0;

    uint64_t load_started = monotonic_ns();
    char library_fd_path[64];
    int path_length = snprintf(
        library_fd_path,
        sizeof(library_fd_path),
        "/proc/self/fd/%d",
        library_fd
    );
    if (path_length < 0 || (size_t)path_length >= sizeof(library_fd_path)) {
        result = report_error(8, "kernel library path is too long");
        goto cleanup;
    }
    library_handle = dlopen(library_fd_path, RTLD_NOW | RTLD_LOCAL);
    if (library_handle == NULL) {
        result = report_error(8, "dlopen failed for packaged kernel");
        goto cleanup;
    }
    (void)dlerror();
    if (dlsym(library_handle, manifest.value[FIELD_KERNEL_SYMBOL]) == NULL
        || dlerror() != NULL) {
        result = report_error(8, "kernel symbol is missing");
        goto cleanup;
    }
    (void)dlerror();
    void *entry_address = dlsym(library_handle, manifest.value[FIELD_ENTRY_SYMBOL]);
    const char *symbol_error = dlerror();
    if (entry_address == NULL || symbol_error != NULL) {
        result = report_error(8, "ABI entry symbol is missing");
        goto cleanup;
    }
    memcpy(&entry, &entry_address, sizeof(entry));
    uint64_t load_finished = monotonic_ns();
    library_load_ns = load_finished >= load_started ? load_finished - load_started : 0;

    current = calloc((size_t)physical_count, sizeof(int64_t));
    next = calloc((size_t)physical_count, sizeof(int64_t));
    if (current == NULL || next == NULL) {
        result = report_error(7, "buffer allocation failed");
        goto cleanup;
    }
    seed_state(manifest.value[FIELD_KERNEL], current, width, height,
               physical_width, halo_cells, halo_rows);
    process_ready = monotonic_ns();
    kernel_started = process_ready;
    for (uint64_t generation = 0; generation < generations; ++generation) {
        int64_t trap_flag = 0;
        int64_t status = entry(
            current,
            (int64_t)physical_count,
            (int64_t)physical_width,
            (int64_t)physical_height,
            next,
            (int64_t)physical_count,
            &trap_flag
        );
        if (trap_flag != 0) {
            char message[96];
            snprintf(message, sizeof(message), "checked S3 runtime trap at generation %" PRIu64, generation);
            result = report_error(9, message);
            goto cleanup;
        }
        if (status != 0) {
            char message[96];
            snprintf(message, sizeof(message), "kernel returned nonzero status %" PRId64, status);
            result = report_error(10, message);
            goto cleanup;
        }
        for (uint64_t index = 0; index < physical_count; ++index) {
            if (next[index] < (int64_t)domain_min
                || next[index] > (int64_t)domain_max) {
                result = report_error(10, "kernel output is outside the declared value domain");
                goto cleanup;
            }
        }
        int64_t *swap = current;
        current = next;
        next = swap;
    }
    uint64_t kernel_finished = monotonic_ns();
    kernel_total_ns = kernel_finished >= kernel_started ? kernel_finished - kernel_started : 0;
    (void)hash_logical_state(current, width, height, physical_width,
                             halo_cells, halo_rows, state_sha256);
    resident_bytes = current_resident_bytes();

cleanup:
    if (library_handle != NULL) {
        if (dlclose(library_handle) != 0 && result == 0) {
            result = report_error(11, "dlclose failed while releasing kernel library");
        }
    }
    if (executable_fd >= 0) {
        close(executable_fd);
    }
    if (library_fd >= 0) {
        close(library_fd);
    }
    if (directory_fd >= 0) {
        close(directory_fd);
    }
    free(current);
    free(next);
    if (result != 0) {
        return result;
    }

    uint64_t ns_per_generation = generations == 0 ? 0 : kernel_total_ns / generations;
    printf(
        "S3_RESULT kernel=%s width=%" PRIu64 " height=%" PRIu64
        " generations=%" PRIu64 " main_setup_ns=%" PRIu64
        " package_verify_ns=%" PRIu64 " library_load_ns=%" PRIu64
        " kernel_total_ns=%" PRIu64 " ns_per_generation=%" PRIu64
        " resident_bytes=%" PRIu64 " state_sha256=%s\n",
        manifest.value[FIELD_KERNEL], width, height, generations, main_setup_ns,
        package_verify_ns, library_load_ns, kernel_total_ns, ns_per_generation,
        resident_bytes, state_sha256
    );
    return 0;
}
#endif

#ifdef S3_COMPUTE_HOST_API_LIBRARY
#include "compute_host_api.inc"
#endif
