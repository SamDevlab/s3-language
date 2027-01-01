#ifndef S3_SCIENTIFIC_STENCIL_CONTROLS_H
#define S3_SCIENTIFIC_STENCIL_CONTROLS_H

#include <stddef.h>
#include <stdint.h>

void stencil5point_physical_step(
    const int64_t *current,
    int64_t *next,
    size_t physical_width,
    size_t physical_height
);

int stencil5point_physical_valid(
    const int64_t *state,
    size_t physical_width,
    size_t physical_height
);

#endif
