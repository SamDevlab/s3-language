/* C reference for the ternary matvec, with the same C-ABI as the S3 export:
 * every slice travels as (pointer, length). */
#include <stdint.h>

int64_t ternary_matvec_mul(const int64_t *__restrict w, int64_t w_len,
                           const int64_t *__restrict x, int64_t x_len,
                           int64_t *__restrict y, int64_t y_len,
                           int64_t rows, int64_t cols) {
    (void)w_len; (void)x_len; (void)y_len;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t *row = w + r * cols;
        int64_t acc = 0;
        for (int64_t j = 0; j < cols; j++) acc += row[j] * x[j];
        y[r] = acc;
    }
    return 0;
}
