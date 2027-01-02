/* Strong C reference for BitNet 2-bit MatVec and FFN block.
 *
 * Unlike bitnet_block_ref.c (one trit extracted per inner iteration, which GCC
 * does not vectorize), this file uses 4-row tiles, 32-trit words, and int32
 * accumulators so -O3 -march=native can autovectorize. Same C-ABI as the naive
 * reference. Numerics are exact integer for the linear layers.
 */
#include <math.h>
#include <stdint.h>

void c_bitnet2b_matvec_opt(
    const int64_t *w_packed,
    const int16_t *x_q,
    int64_t *y_acc,
    int64_t rows,
    int64_t cols
) {
    const int64_t words = cols / 32;
    int64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const uint64_t *w0 = (const uint64_t *)(w_packed + (r + 0) * words);
        const uint64_t *w1 = (const uint64_t *)(w_packed + (r + 1) * words);
        const uint64_t *w2 = (const uint64_t *)(w_packed + (r + 2) * words);
        const uint64_t *w3 = (const uint64_t *)(w_packed + (r + 3) * words);
        for (int64_t k = 0; k < words; ++k) {
            uint64_t p0 = w0[k], p1 = w1[k], p2 = w2[k], p3 = w3[k];
            const int16_t *xp = x_q + k * 32;
            for (int b = 0; b < 32; ++b) {
                const int16_t xv = xp[b];
                a0 += ((int)(p0 & 3u) - 1) * xv;
                a1 += ((int)(p1 & 3u) - 1) * xv;
                a2 += ((int)(p2 & 3u) - 1) * xv;
                a3 += ((int)(p3 & 3u) - 1) * xv;
                p0 >>= 2;
                p1 >>= 2;
                p2 >>= 2;
                p3 >>= 2;
            }
        }
        y_acc[r + 0] = a0;
        y_acc[r + 1] = a1;
        y_acc[r + 2] = a2;
        y_acc[r + 3] = a3;
    }
    for (; r < rows; ++r) {
        int64_t acc = 0;
        const uint64_t *wr = (const uint64_t *)(w_packed + r * words);
        for (int64_t k = 0; k < words; ++k) {
            uint64_t word = wr[k];
            const int16_t *xp = x_q + k * 32;
            for (int b = 0; b < 32; ++b) {
                acc += ((int64_t)(word & 3u) - 1) * (int64_t)xp[b];
                word >>= 2;
            }
        }
        y_acc[r] = acc;
    }
}

static void rmsnorm_opt(const double *x, const double *gamma, double *out, int64_t d, double eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < d; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / (double)d + eps);
    for (int64_t i = 0; i < d; ++i) out[i] = x[i] * inv * gamma[i];
}

static double quantize_opt(const double *x, int16_t *q_out, int64_t d) {
    double absmax = 0.0;
    for (int64_t i = 0; i < d; ++i) {
        const double av = x[i] < 0.0 ? -x[i] : x[i];
        if (av > absmax) absmax = av;
    }
    if (absmax <= 0.0) {
        for (int64_t i = 0; i < d; ++i) q_out[i] = 0;
        return 0.0;
    }
    const double inv = 364.0 / absmax;
    for (int64_t i = 0; i < d; ++i) {
        double s = x[i] * inv;
        double r = s + (s >= 0.0 ? 0.5 : -0.5);
        if (r > 364.0) r = 364.0;
        if (r < -364.0) r = -364.0;
        q_out[i] = (int16_t)r; /* toward-zero after +/-0.5 matches round-half-away for this range */
        /* Use explicit trunc toward zero via cast after the +/-0.5 bias. */
        q_out[i] = (int16_t)((int)r);
    }
    return absmax / 364.0;
}

int64_t c_bitnet_ffn_block_opt(
    const double *x, const double *gamma,
    const int64_t *w_gate, const int64_t *w_up, const int64_t *w_down,
    double *out, double *scratch_f64, int16_t *scratch_q,
    int64_t *gate_acc, int64_t *up_acc,
    int64_t d_model, int64_t d_ff,
    double eps, double alpha_gate, double alpha_up, double alpha_down
) {
    rmsnorm_opt(x, gamma, scratch_f64, d_model, eps);
    const double scale_in = quantize_opt(scratch_f64, scratch_q, d_model);
    c_bitnet2b_matvec_opt(w_gate, scratch_q, gate_acc, d_ff, d_model);
    c_bitnet2b_matvec_opt(w_up, scratch_q, up_acc, d_ff, d_model);
    const double sg = scale_in * alpha_gate;
    const double su = scale_in * alpha_up;
    for (int64_t j = 0; j < d_ff; ++j) {
        const double g = (double)gate_acc[j] * sg;
        if (g > 0.0) {
            const double u = (double)up_acc[j] * su;
            scratch_f64[j] = g * g * u;
        } else {
            scratch_f64[j] = 0.0;
        }
    }
    const double scale_mid = quantize_opt(scratch_f64, scratch_q, d_ff);
    c_bitnet2b_matvec_opt(w_down, scratch_q, gate_acc, d_model, d_ff);
    const double sd = scale_mid * alpha_down;
    for (int64_t i = 0; i < d_model; ++i) {
        out[i] = x[i] + (double)gate_acc[i] * sd;
    }
    return 0;
}
