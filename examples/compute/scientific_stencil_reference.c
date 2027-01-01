#include "scientific_stencil_reference.h"

#include <stdlib.h>
#include <string.h>

void stencil5point_reference_step(
    const int64_t *current,
    int64_t *next,
    size_t width,
    size_t height
) {
    for (size_t row = 0; row < height; ++row) {
        for (size_t column = 0; column < width; ++column) {
            size_t index = row * width + column;
            int64_t sum = current[index];
            if (row > 0) sum += current[index - width];
            if (row + 1 < height) sum += current[index + width];
            if (column > 0) sum += current[index - 1];
            if (column + 1 < width) sum += current[index + 1];
            next[index] = (sum + 2) / 5;
        }
    }
}

int stencil5point_reference_run(
    const int64_t *initial,
    size_t width,
    size_t height,
    size_t generations,
    int64_t *output
) {
    if (initial == NULL || output == NULL || width < 3 || height < 3
        || width > SIZE_MAX / height || width * height > SIZE_MAX / sizeof(int64_t)) {
        return -1;
    }
    size_t count = width * height;
    int64_t *first = calloc(count, sizeof(int64_t));
    int64_t *second = calloc(count, sizeof(int64_t));
    if (first == NULL || second == NULL) {
        free(first);
        free(second);
        return -1;
    }
    memcpy(first, initial, count * sizeof(int64_t));
    int64_t *current = first;
    int64_t *next = second;
    for (size_t generation = 0; generation < generations; ++generation) {
        stencil5point_reference_step(current, next, width, height);
        int64_t *swap = current;
        current = next;
        next = swap;
    }
    memcpy(output, current, count * sizeof(int64_t));
    free(first);
    free(second);
    return 0;
}
