/* Fair C references matching S3's packed layouts with identical C-ABI:
 *   1) c_packed_mul: int8_t weights (trit) x int16_t activations (tryte) -> int64_t
 *   2) c_bitnet2b:   2-bit packed uint64_t words (32 trits/word) x int16_t -> int64_t
 */
#include <stdint.h>

int64_t c_packed_mul(const int8_t *__restrict w, int64_t w_len,
                     const int16_t *__restrict x, int64_t x_len,
                     int64_t *__restrict y, int64_t y_len,
                     int64_t rows, int64_t cols) {
    (void)w_len; (void)x_len; (void)y_len;
    for (int64_t r = 0; r < rows; r++) {
        const int8_t *row = w + r * cols;
        int64_t acc = 0;
        for (int64_t j = 0; j < cols; j++) {
            acc += (int64_t)row[j] * (int64_t)x[j];
        }
        y[r] = acc;
    }
    return 0;
}

int64_t c_bitnet2b(const uint64_t *__restrict w_packed, int64_t w_len,
                   const int16_t *__restrict x, int64_t x_len,
                   int64_t *__restrict y, int64_t y_len,
                   int64_t rows, int64_t cols) {
    (void)w_len; (void)x_len; (void)y_len;
    int64_t words_per_row = cols / 32;
    for (int64_t r = 0; r < rows; r++) {
        const uint64_t *row = w_packed + r * words_per_row;
        int64_t acc = 0;
        for (int64_t k = 0; k < words_per_row; k++) {
            uint64_t word = row[k];
            const int16_t *xp = x + k * 32;
            for (int b = 0; b < 32; b++) {
                int64_t code = (int64_t)(word & 3ULL) - 1;
                acc += code * (int64_t)xp[b];
                word >>= 2;
            }
        }
        y[r] = acc;
    }
    return 0;
}
