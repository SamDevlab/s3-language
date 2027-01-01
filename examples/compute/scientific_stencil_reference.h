#ifndef S3_SCIENTIFIC_STENCIL_REFERENCE_H
#define S3_SCIENTIFIC_STENCIL_REFERENCE_H

#include <stdint.h>
#include <stddef.h>

void stencil5point_reference_step(
    const int64_t *current,
    int64_t *next,
    size_t width,
    size_t height
);

int stencil5point_reference_run(
    const int64_t *initial,
    size_t width,
    size_t height,
    size_t generations,
    int64_t *output
);

#endif
