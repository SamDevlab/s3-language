#include <math.h>
#include <stdint.h>

static int16_t quantize_abs_tryte_c(double v) {
    if (v >= 364.0) return 364;
    int16_t q = 0;
    if (v >= 256.0) { q += 256; v -= 256.0; }
    if (v >= 128.0) { q += 128; v -= 128.0; }
    if (v >= 64.0)  { q += 64;  v -= 64.0;  }
    if (v >= 32.0)  { q += 32;  v -= 32.0;  }
    if (v >= 16.0)  { q += 16;  v -= 16.0;  }
    if (v >= 8.0)   { q += 8;   v -= 8.0;   }
    if (v >= 4.0)   { q += 4;   v -= 4.0;   }
    if (v >= 2.0)   { q += 2;   v -= 2.0;   }
    if (v >= 1.0)   { q += 1; }
    return q;
}

static void bitnet_rmsnorm_c(const double *x, const double *gamma, double *out, int64_t d, double eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < d; ++i) ss += x[i] * x[i];
    double inv_rms = 1.0 / sqrt(ss / (double)d + eps);
    for (int64_t i = 0; i < d; ++i) out[i] = x[i] * inv_rms * gamma[i];
}

static double bitnet_quantize_tryte_c(const double *x, int16_t *q_out, int64_t d) {
    double absmax = 0.0;
    for (int64_t i = 0; i < d; ++i) {
        double av = x[i] < 0.0 ? -x[i] : x[i];
        if (av > absmax) absmax = av;
    }
    if (absmax <= 0.0) {
        for (int64_t i = 0; i < d; ++i) q_out[i] = 0;
        return 0.0;
    }
    double inv_scale = 364.0 / absmax;
    for (int64_t i = 0; i < d; ++i) {
        double s = x[i] * inv_scale;
        if (s >= 0.0) q_out[i] = quantize_abs_tryte_c(s + 0.5);
        else q_out[i] = (int16_t)(-quantize_abs_tryte_c(-s + 0.5));
    }
    return absmax / 364.0;
}

static void bitnet_linear_2b_c(const int64_t *w_packed, const int16_t *x_q, int64_t *y_acc, int64_t rows, int64_t cols) {
    int64_t words_per_row = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        int64_t wbase = r * words_per_row;
        for (int64_t k = 0; k < words_per_row; ++k) {
            uint64_t word = (uint64_t)w_packed[wbase + k];
            int64_t xbase = k * 32;
            for (int64_t b = 0; b < 32; ++b) {
                int64_t code = (int64_t)(word & 3ULL) - 1;
                acc += code * (int64_t)x_q[xbase + b];
                word >>= 2;
            }
        }
        y_acc[r] = acc;
    }
}

int64_t c_bitnet_ffn_block(
    const double *x, const double *gamma,
    const int64_t *w_gate, const int64_t *w_up, const int64_t *w_down,
    double *out, double *scratch_f64, int16_t *scratch_q,
    int64_t *gate_acc, int64_t *up_acc,
    int64_t d_model, int64_t d_ff,
    double eps, double alpha_gate, double alpha_up, double alpha_down
) {
    bitnet_rmsnorm_c(x, gamma, scratch_f64, d_model, eps);
    double scale_in = bitnet_quantize_tryte_c(scratch_f64, scratch_q, d_model);
    bitnet_linear_2b_c(w_gate, scratch_q, gate_acc, d_ff, d_model);
    bitnet_linear_2b_c(w_up, scratch_q, up_acc, d_ff, d_model);
    double sg = scale_in * alpha_gate;
    double su = scale_in * alpha_up;
    for (int64_t j = 0; j < d_ff; ++j) {
        double g = (double)gate_acc[j] * sg;
        if (g > 0.0) {
            double u = (double)up_acc[j] * su;
            scratch_f64[j] = g * g * u;
        } else {
            scratch_f64[j] = 0.0;
        }
    }
    double scale_mid = bitnet_quantize_tryte_c(scratch_f64, scratch_q, d_ff);
    bitnet_linear_2b_c(w_down, scratch_q, gate_acc, d_model, d_ff);
    double sd = scale_mid * alpha_down;
    for (int64_t i = 0; i < d_model; ++i) {
        out[i] = x[i] + (double)gate_acc[i] * sd;
    }
    return 0;
}
