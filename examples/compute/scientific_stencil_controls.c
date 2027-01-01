#include "scientific_stencil_controls.h"

void stencil5point_physical_step(
    const int64_t *current,
    int64_t *next,
    size_t physical_width,
    size_t physical_height
) {
    for (size_t row = 0; row < physical_height; ++row) {
        for (size_t column = 0; column < physical_width; ++column) {
            size_t index = row * physical_width + column;
            if (row == 0 || row + 1 == physical_height
                || column == 0 || column + 1 == physical_width) {
                next[index] = 0;
                continue;
            }
            int64_t sum = current[index]
                + current[index - physical_width]
                + current[index + physical_width]
                + current[index - 1]
                + current[index + 1];
            next[index] = (sum + 2) / 5;
        }
    }
}

int stencil5point_physical_valid(
    const int64_t *state,
    size_t physical_width,
    size_t physical_height
) {
    for (size_t row = 0; row < physical_height; ++row) {
        for (size_t column = 0; column < physical_width; ++column) {
            size_t index = row * physical_width + column;
            int64_t value = state[index];
            if (value < 0 || value > 255) {
                return 0;
            }
            if ((row == 0 || row + 1 == physical_height
                 || column == 0 || column + 1 == physical_width)
                && value != 0) {
                return 0;
            }
        }
    }
    return 1;
}
