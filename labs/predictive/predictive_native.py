"""Native C11 Predictive Compute Reference & High-Speed Accelerator.

Compiles a lightweight, zero-dependency C11 shared library (with GCC -O3)
implementing:
  - Byte-exact isolated-buffer Brent cycle jumping for deterministic CA grids
  - Compiled C11 conventional CA steppers (Conway, HighLife, Rule 30, Rule 110,
    Rule 90, Cyclic Ternary) for apples-to-apples speed comparison vs Python & S3
  - Native bit-packed GF(2) Rule 90/150 binary matrix exponentiation (W <= 256)
  - Native 64-bit modular scalar affine fast exponentiation (with __int128)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from array import array
from pathlib import Path
from typing import Sequence

from labs.predictive.predictive_compute import PredictiveCertificate, PredictiveExecutionResult

CA_KIND_MAP: dict[str, int] = {
    "conway": 0,
    "highlife": 1,
    "rule30": 2,
    "rule110": 3,
    "rule90": 4,
    "cyclic_ternary": 5,
}

_C11_SOURCE = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void step_ca_once(int32_t kind, const int64_t *cur, int32_t w, int32_t h, int64_t *nxt) {
    if (kind == 0 || kind == 1) {
        /* 0: Conway (B3/S23), 1: HighLife (B36/S23) */
        const int is_hl = (kind == 1);
        for (int32_t r = 0; r < h; ++r) {
            for (int32_t c = 0; c < w; ++c) {
                int nbrs = 0;
                int32_t r0 = r > 0 ? r - 1 : 0;
                int32_t r1 = r + 1 < h ? r + 1 : h - 1;
                int32_t c0 = c > 0 ? c - 1 : 0;
                int32_t c1 = c + 1 < w ? c + 1 : w - 1;
                for (int32_t rr = r0; rr <= r1; ++rr) {
                    const int32_t row_off = rr * w;
                    for (int32_t cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == c) continue;
                        nbrs += (cur[row_off + cc] != 0) ? 1 : 0;
                    }
                }
                int64_t alive = cur[r * w + c];
                if (alive) {
                    nxt[r * w + c] = (nbrs == 2 || nbrs == 3) ? 1 : 0;
                } else {
                    nxt[r * w + c] = (nbrs == 3 || (is_hl && nbrs == 6)) ? 1 : 0;
                }
            }
        }
    } else if (kind == 2 || kind == 3 || kind == 4) {
        /* 2: Rule 30, 3: Rule 110, 4: Rule 90 over fixed-zero 1D boundary */
        const uint32_t rule = (kind == 2) ? 30U : ((kind == 3) ? 110U : 90U);
        const int32_t n = w * h;
        for (int32_t i = 0; i < n; ++i) {
            int32_t l = (i > 0) ? (int32_t)(cur[i - 1] & 1) : 0;
            int32_t c = (int32_t)(cur[i] & 1);
            int32_t r = (i + 1 < n) ? (int32_t)(cur[i + 1] & 1) : 0;
            uint32_t code = (uint32_t)((l << 2) | (c << 1) | r);
            nxt[i] = (int64_t)((rule >> code) & 1U);
        }
    } else {
        /* 5: Cyclic Ternary Moore neighborhood */
        for (int32_t r = 0; r < h; ++r) {
            for (int32_t c = 0; c < w; ++c) {
                int64_t s = cur[r * w + c];
                int64_t target = (s + 1) % 3;
                int found = 0;
                int32_t r0 = r > 0 ? r - 1 : 0;
                int32_t r1 = r + 1 < h ? r + 1 : h - 1;
                int32_t c0 = c > 0 ? c - 1 : 0;
                int32_t c1 = c + 1 < w ? c + 1 : w - 1;
                for (int32_t rr = r0; rr <= r1 && !found; ++rr) {
                    const int32_t row_off = rr * w;
                    for (int32_t cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == c) continue;
                        if (cur[row_off + cc] == target) {
                            found = 1;
                            break;
                        }
                    }
                }
                nxt[r * w + c] = found ? target : s;
            }
        }
    }
}

int32_t s3_c11_conventional_ca(
    int32_t kind,
    const int64_t *init,
    int32_t w,
    int32_t h,
    int64_t steps,
    int64_t *out_state,
    int64_t *out_ns
) {
    int64_t t0 = now_ns();
    size_t n = (size_t)w * (size_t)h;
    size_t bytes = n * sizeof(int64_t);
    int64_t *a = (int64_t *)malloc(bytes);
    int64_t *b = (int64_t *)malloc(bytes);
    if (!a || !b) {
        free(a); free(b);
        return -1;
    }
    memcpy(a, init, bytes);
    for (int64_t s = 0; s < steps; ++s) {
        step_ca_once(kind, a, w, h, b);
        int64_t *tmp = a; a = b; b = tmp;
    }
    memcpy(out_state, a, bytes);
    free(a); free(b);
    *out_ns = now_ns() - t0;
    return 0;
}

int32_t s3_c11_brent_ca(
    int32_t kind,
    const int64_t *init,
    int32_t w,
    int32_t h,
    int64_t steps,
    int64_t budget,
    int64_t *out_state,
    int64_t *out_mu,
    int64_t *out_lam,
    int64_t *out_steps_taken,
    int32_t *out_found,
    int64_t *out_disc_ns,
    int64_t *out_ver_ns,
    int64_t *out_exec_ns
) {
    int64_t t_disc0 = now_ns();
    size_t n = (size_t)w * (size_t)h;
    size_t bytes = n * sizeof(int64_t);

    if (steps == 0) {
        if (out_state != init) memcpy(out_state, init, bytes);
        *out_mu = 0; *out_lam = 0; *out_steps_taken = 0; *out_found = 0;
        *out_disc_ns = 0; *out_ver_ns = 0; *out_exec_ns = now_ns() - t_disc0;
        return 0;
    }

    int64_t *tortoise = (int64_t *)malloc(bytes);
    int64_t *hare = (int64_t *)malloc(bytes);
    int64_t *tmp = (int64_t *)malloc(bytes);
    if (!tortoise || !hare || !tmp) {
        free(tortoise); free(hare); free(tmp);
        return -1;
    }

    int64_t power = 1, lam = 1;
    memcpy(tortoise, init, bytes);
    step_ca_once(kind, tortoise, w, h, hare);
    int64_t steps_taken = 1;
    int64_t cap = (steps < budget) ? steps : budget;
    int32_t found = 0;

    while (steps_taken < cap) {
        if (memcmp(tortoise, hare, bytes) == 0) {
            found = 1;
            break;
        }
        if (power == lam) {
            memcpy(tortoise, hare, bytes);
            power *= 2;
            lam = 0;
        }
        step_ca_once(kind, hare, w, h, tmp);
        int64_t *swap = hare; hare = tmp; tmp = swap;
        steps_taken++;
        lam++;
    }
    if (!found && memcmp(tortoise, hare, bytes) == 0) {
        found = 1;
    }

    if (!found) {
        int64_t t_exec0 = now_ns();
        *out_disc_ns = t_exec0 - t_disc0;
        while (steps_taken < steps) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
        *out_mu = 0; *out_lam = 0; *out_steps_taken = steps_taken; *out_found = 0;
        *out_ver_ns = 0;
        *out_exec_ns = now_ns() - t_exec0;
        free(tortoise); free(hare); free(tmp);
        return 0;
    }

    int64_t t_ver0 = now_ns();
    *out_disc_ns = t_ver0 - t_disc0;

    /* Phase 2: Find mu */
    memcpy(tortoise, init, bytes);
    memcpy(hare, init, bytes);
    for (int64_t i = 0; i < lam; ++i) {
        step_ca_once(kind, hare, w, h, tmp);
        int64_t *swap = hare; hare = tmp; tmp = swap;
        steps_taken++;
    }
    int64_t mu = 0;
    while (memcmp(tortoise, hare, bytes) != 0) {
        step_ca_once(kind, tortoise, w, h, tmp);
        { int64_t *swap = tortoise; tortoise = tmp; tmp = swap; }
        step_ca_once(kind, hare, w, h, tmp);
        { int64_t *swap = hare; hare = tmp; tmp = swap; }
        steps_taken += 2;
        mu++;
    }

    /* Independent byte-exact verification across full period lam */
    memcpy(tmp, tortoise, bytes);
    int64_t *chk = (int64_t *)malloc(bytes);
    if (!chk) { free(tortoise); free(hare); free(tmp); return -1; }
    for (int64_t i = 0; i < lam; ++i) {
        step_ca_once(kind, tmp, w, h, chk);
        int64_t *swap = tmp; tmp = chk; chk = swap;
        steps_taken++;
    }
    if (memcmp(tmp, tortoise, bytes) != 0) {
        free(chk); free(tortoise); free(hare); free(tmp);
        return -2;
    }
    free(chk);

    int64_t t_exec0 = now_ns();
    *out_ver_ns = t_exec0 - t_ver0;

    if (steps <= mu) {
        memcpy(hare, init, bytes);
        for (int64_t i = 0; i < steps; ++i) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
    } else {
        int64_t rem = (steps - mu) % lam;
        memcpy(hare, tortoise, bytes);
        for (int64_t i = 0; i < rem; ++i) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
    }
    *out_mu = mu;
    *out_lam = lam;
    *out_steps_taken = steps_taken;
    *out_found = 1;
    *out_exec_ns = now_ns() - t_exec0;
    free(tortoise); free(hare); free(tmp);
    return 0;
}

int32_t s3_c11_gf2_fast_forward(
    const uint64_t *init_words,
    int32_t w,
    int32_t rule,
    int32_t periodic,
    uint64_t steps,
    uint64_t *out_words,
    int64_t *out_ns
) {
    /* Supports width up to 256 cells (4 x uint64_t words per column) */
    if (w <= 0 || w > 256 || (rule != 90 && rule != 150)) return -1;
    int64_t t0 = now_ns();
    int32_t nwords = (w + 63) / 64;
    uint64_t base[256][4];
    uint64_t res[256][4];
    uint64_t tmp[256][4];
    memset(base, 0, sizeof(base));
    memset(res, 0, sizeof(res));

    for (int32_t j = 0; j < w; ++j) {
        res[j][j >> 6] |= (1ULL << (j & 63));
        if (rule == 150) base[j][j >> 6] ^= (1ULL << (j & 63));
        int32_t l = periodic ? ((j - 1 + w) % w) : (j - 1);
        int32_t r = periodic ? ((j + 1) % w) : (j + 1);
        if (l >= 0) base[j][l >> 6] ^= (1ULL << (l & 63));
        if (r < w)  base[j][r >> 6] ^= (1ULL << (r & 63));
    }

    uint64_t e = steps;
    while (e > 0) {
        if (e & 1ULL) {
            memset(tmp, 0, sizeof(tmp));
            for (int32_t j = 0; j < w; ++j) {
                for (int32_t kw = 0; kw < nwords; ++kw) {
                    uint64_t bits = base[j][kw];
                    while (bits) {
                        int bit = __builtin_ctzll(bits);
                        int32_t k = (kw << 6) + bit;
                        for (int32_t ow = 0; ow < nwords; ++ow) {
                            tmp[j][ow] ^= res[k][ow];
                        }
                        bits &= bits - 1;
                    }
                }
            }
            memcpy(res, tmp, sizeof(res));
        }
        e >>= 1;
        if (e > 0) {
            memset(tmp, 0, sizeof(tmp));
            for (int32_t j = 0; j < w; ++j) {
                for (int32_t kw = 0; kw < nwords; ++kw) {
                    uint64_t bits = base[j][kw];
                    while (bits) {
                        int bit = __builtin_ctzll(bits);
                        int32_t k = (kw << 6) + bit;
                        for (int32_t ow = 0; ow < nwords; ++ow) {
                            tmp[j][ow] ^= base[k][ow];
                        }
                        bits &= bits - 1;
                    }
                }
            }
            memcpy(base, tmp, sizeof(base));
        }
    }

    for (int32_t ow = 0; ow < nwords; ++ow) out_words[ow] = 0;
    for (int32_t j = 0; j < w; ++j) {
        if ((init_words[j >> 6] >> (j & 63)) & 1ULL) {
            for (int32_t ow = 0; ow < nwords; ++ow) {
                out_words[ow] ^= res[j][ow];
            }
        }
    }
    *out_ns = now_ns() - t0;
    return 0;
}

static void gf2_poly_mul_mod_w(
    const uint64_t *a,
    const uint64_t *b,
    int32_t width,
    uint64_t *out
) {
    int32_t nwords = (width + 63) >> 6;
    uint64_t prod[9];
    memset(prod, 0, sizeof(prod));
    for (int32_t wi = 0; wi < nwords; ++wi) {
        uint64_t w = b[wi];
        while (w) {
            int bit = __builtin_ctzll(w);
            int32_t k = (wi << 6) + bit;
            int32_t ws = k >> 6;
            int32_t bs = k & 63;
            if (bs == 0) {
                for (int32_t i = 0; i < nwords; ++i) {
                    prod[ws + i] ^= a[i];
                }
            } else {
                for (int32_t i = 0; i < nwords; ++i) {
                    prod[ws + i] ^= (a[i] << bs);
                    prod[ws + i + 1] ^= (a[i] >> (64 - bs));
                }
            }
            w &= (w - 1);
        }
    }
    int32_t rws = width >> 6;
    int32_t rbs = width & 63;
    uint64_t tail_mask = rbs ? ((1ULL << rbs) - 1ULL) : ~0ULL;
    for (int32_t i = 0; i < nwords; ++i) {
        uint64_t hi = (rbs == 0)
            ? prod[i + rws]
            : ((prod[i + rws] >> rbs) | (prod[i + rws + 1] << (64 - rbs)));
        out[i] = prod[i] ^ hi;
    }
    out[nwords - 1] &= tail_mask;
}

static void gf2_poly_square_mod_w(
    const uint64_t *a,
    int32_t width,
    uint64_t *out
) {
    int32_t nwords = (width + 63) >> 6;
    uint64_t tmp[4] = {0, 0, 0, 0};
    for (int32_t wi = 0; wi < nwords; ++wi) {
        uint64_t w = a[wi];
        while (w) {
            int bit = __builtin_ctzll(w);
            int32_t deg = ((wi << 6) + bit) * 2;
            if (deg >= width) deg -= width;
            tmp[deg >> 6] ^= (1ULL << (deg & 63));
            w &= (w - 1);
        }
    }
    for (int32_t i = 0; i < nwords; ++i) out[i] = tmp[i];
}

int32_t s3_c11_gf2_circulant_fast_forward(
    const uint64_t *in_words,
    int32_t width,
    int32_t rule,
    uint64_t steps,
    uint64_t *out_words,
    int64_t *out_ns
) {
    if (width <= 0 || width > 256) return -1;
    if (rule != 60 && rule != 90 && rule != 102 && rule != 150) return -1;
    int64_t t0 = now_ns();
    int32_t nwords = (width + 63) >> 6;
    for (int32_t i = 0; i < 4; ++i) out_words[i] = 0;
    if (steps == 0) {
        for (int32_t i = 0; i < nwords; ++i) out_words[i] = in_words[i];
        *out_ns = now_ns() - t0;
        return 0;
    }
    uint64_t poly[4] = {0, 0, 0, 0};
    int c_l = (rule == 60 || rule == 90 || rule == 150);
    int c_c = (rule == 60 || rule == 102 || rule == 150);
    int c_r = (rule == 90 || rule == 102 || rule == 150);
    if (c_l) { int32_t p = 1 % width; poly[p >> 6] ^= (1ULL << (p & 63)); }
    if (c_c) { poly[0] ^= 1ULL; }
    if (c_r) { int32_t p = (width - 1) % width; poly[p >> 6] ^= (1ULL << (p & 63)); }

    uint64_t res[4] = {1ULL, 0, 0, 0};
    uint64_t tmp[4] = {0, 0, 0, 0};
    uint64_t rem = steps;
    while (rem > 0) {
        if (rem & 1ULL) {
            gf2_poly_mul_mod_w(res, poly, width, tmp);
            for (int32_t i = 0; i < nwords; ++i) res[i] = tmp[i];
        }
        rem >>= 1;
        if (rem > 0) {
            gf2_poly_square_mod_w(poly, width, tmp);
            for (int32_t i = 0; i < nwords; ++i) poly[i] = tmp[i];
        }
    }
    gf2_poly_mul_mod_w(res, in_words, width, out_words);
    *out_ns = now_ns() - t0;
    return 0;
}

typedef struct {
    int64_t cap_cells;
    int64_t cap_words;
    int64_t *tortoise;
    int64_t *hare;
    int64_t *tmp;
    int64_t *chk;
    int64_t *unpacked_io;
    uint64_t *pk_tortoise;
    uint64_t *pk_hare;
    uint64_t alloc_count;
    uint64_t warm_reuse_count;
} S3CAWorkspace;

S3CAWorkspace *s3_c11_ws_create(void) {
    S3CAWorkspace *ws = (S3CAWorkspace *)calloc(1, sizeof(S3CAWorkspace));
    return ws;
}

static void s3_c11_ws_free_buffers(S3CAWorkspace *ws) {
    if (!ws) return;
    free(ws->tortoise); ws->tortoise = NULL;
    free(ws->hare); ws->hare = NULL;
    free(ws->tmp); ws->tmp = NULL;
    free(ws->chk); ws->chk = NULL;
    free(ws->unpacked_io); ws->unpacked_io = NULL;
    free(ws->pk_tortoise); ws->pk_tortoise = NULL;
    free(ws->pk_hare); ws->pk_hare = NULL;
    ws->cap_cells = 0;
    ws->cap_words = 0;
}

void s3_c11_ws_destroy(S3CAWorkspace *ws) {
    if (!ws) return;
    s3_c11_ws_free_buffers(ws);
    free(ws);
}

static int32_t s3_c11_ws_ensure(S3CAWorkspace *ws, int64_t n) {
    if (!ws || n <= 0) return -1;
    if (n <= ws->cap_cells) {
        ws->warm_reuse_count++;
        return 0;
    }
    int64_t new_cap = (n < 256) ? 256 : n;
    int64_t new_words = (new_cap + 63) / 64;
    size_t cell_bytes = (size_t)new_cap * sizeof(int64_t);
    size_t word_bytes = (size_t)new_words * sizeof(uint64_t);

    s3_c11_ws_free_buffers(ws);
    ws->tortoise = (int64_t *)malloc(cell_bytes);
    ws->hare = (int64_t *)malloc(cell_bytes);
    ws->tmp = (int64_t *)malloc(cell_bytes);
    ws->chk = (int64_t *)malloc(cell_bytes);
    ws->unpacked_io = (int64_t *)malloc(cell_bytes);
    ws->pk_tortoise = (uint64_t *)malloc(word_bytes);
    ws->pk_hare = (uint64_t *)malloc(word_bytes);
    if (!ws->tortoise || !ws->hare || !ws->tmp || !ws->chk || !ws->unpacked_io || !ws->pk_tortoise || !ws->pk_hare) {
        s3_c11_ws_free_buffers(ws);
        return -1;
    }
    ws->cap_cells = new_cap;
    ws->cap_words = new_words;
    ws->alloc_count++;
    return 0;
}

void s3_c11_ws_stats(
    const S3CAWorkspace *ws,
    uint64_t *out_allocs,
    uint64_t *out_warm_reuses,
    int64_t *out_cap_cells,
    int64_t *out_cap_words
) {
    if (!ws) {
        if (out_allocs) *out_allocs = 0;
        if (out_warm_reuses) *out_warm_reuses = 0;
        if (out_cap_cells) *out_cap_cells = 0;
        if (out_cap_words) *out_cap_words = 0;
        return;
    }
    if (out_allocs) *out_allocs = ws->alloc_count;
    if (out_warm_reuses) *out_warm_reuses = ws->warm_reuse_count;
    if (out_cap_cells) *out_cap_cells = ws->cap_cells;
    if (out_cap_words) *out_cap_words = ws->cap_words;
}

static void s3_c11_pack_bits_u64(const int64_t *src, uint64_t *dst, int64_t n, int64_t nwords) {
    for (int64_t w = 0; w < nwords; ++w) dst[w] = 0ULL;
    for (int64_t i = 0; i < n; ++i) {
        if (src[i] & 1LL) {
            dst[i >> 6] |= (1ULL << (i & 63));
        }
    }
}

static void s3_c11_unpack_bits_u64(const uint64_t *src, int64_t *dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = (int64_t)((src[i >> 6] >> (i & 63)) & 1ULL);
    }
}

int32_t s3_c11_ws_conventional_ca(
    S3CAWorkspace *ws,
    int32_t kind,
    const int64_t *init,
    int32_t w,
    int32_t h,
    int64_t steps,
    int64_t *out_state,
    int64_t *out_ns
) {
    int64_t n = (int64_t)w * (int64_t)h;
    if (!ws || w <= 0 || h <= 0 || steps < 0) return -1;
    size_t bytes = (size_t)n * sizeof(int64_t);
    int64_t t0 = now_ns();
    if (steps == 0) {
        memcpy(out_state, init, bytes);
        *out_ns = now_ns() - t0;
        return 0;
    }
    if (s3_c11_ws_ensure(ws, n) != 0) return -1;
    int64_t *cur = ws->tortoise;
    int64_t *nxt = ws->hare;
    memcpy(cur, init, bytes);
    for (int64_t s = 0; s < steps; ++s) {
        step_ca_once(kind, cur, w, h, nxt);
        int64_t *swap = cur; cur = nxt; nxt = swap;
    }
    memcpy(out_state, cur, bytes);
    *out_ns = now_ns() - t0;
    return 0;
}

int32_t s3_c11_ws_brent_ca(
    S3CAWorkspace *ws,
    int32_t kind,
    const int64_t *init,
    int32_t w,
    int32_t h,
    int64_t steps,
    int64_t budget,
    int64_t *out_state,
    int64_t *out_mu,
    int64_t *out_lam,
    int64_t *out_steps_taken,
    int32_t *out_found,
    int64_t *out_disc_ns,
    int64_t *out_ver_ns,
    int64_t *out_exec_ns
) {
    int64_t n = (int64_t)w * (int64_t)h;
    if (!ws || w <= 0 || h <= 0 || steps < 0 || budget < 0) return -1;
    size_t bytes = (size_t)n * sizeof(int64_t);
    int64_t t_disc0 = now_ns();

    if (steps == 0) {
        if (out_state != init) memcpy(out_state, init, bytes);
        *out_mu = 0; *out_lam = 0; *out_steps_taken = 0; *out_found = 0;
        *out_disc_ns = 0; *out_ver_ns = 0; *out_exec_ns = now_ns() - t_disc0;
        return 0;
    }
    if (s3_c11_ws_ensure(ws, n) != 0) return -1;

    int64_t *tortoise = ws->tortoise;
    int64_t *hare = ws->hare;
    int64_t *tmp = ws->tmp;
    int64_t *chk = ws->chk;

    if (budget == 0) {
        *out_disc_ns = 0;
        int64_t t_exec0 = now_ns();
        memcpy(hare, init, bytes);
        for (int64_t i = 0; i < steps; ++i) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
        }
        memcpy(out_state, hare, bytes);
        *out_mu = 0; *out_lam = 0; *out_steps_taken = steps; *out_found = 0;
        *out_ver_ns = 0;
        *out_exec_ns = now_ns() - t_exec0;
        return 0;
    }

    int64_t power = 1, lam = 1;
    memcpy(tortoise, init, bytes);
    step_ca_once(kind, tortoise, w, h, hare);
    int64_t steps_taken = 1;
    int64_t cap = (steps < budget) ? steps : budget;
    int32_t found = 0;
    int64_t mid = n >> 1;

    while (steps_taken < cap) {
        if (tortoise[0] == hare[0] && tortoise[mid] == hare[mid] && memcmp(tortoise, hare, bytes) == 0) {
            found = 1;
            break;
        }
        if (power == lam) {
            memcpy(tortoise, hare, bytes);
            power *= 2;
            lam = 0;
        }
        step_ca_once(kind, hare, w, h, tmp);
        int64_t *swap = hare; hare = tmp; tmp = swap;
        steps_taken++;
        lam++;
    }
    if (!found && memcmp(tortoise, hare, bytes) == 0) {
        found = 1;
    }

    if (!found) {
        int64_t t_exec0 = now_ns();
        *out_disc_ns = t_exec0 - t_disc0;
        while (steps_taken < steps) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
        *out_mu = 0; *out_lam = 0; *out_steps_taken = steps_taken; *out_found = 0;
        *out_ver_ns = 0;
        *out_exec_ns = now_ns() - t_exec0;
        return 0;
    }

    int64_t t_ver0 = now_ns();
    *out_disc_ns = t_ver0 - t_disc0;

    /* Snapshot packed bitbuffer witness for binary rules (0..4) */
    int64_t nwords = (n + 63) / 64;
    if (kind <= 4) {
        s3_c11_pack_bits_u64(tortoise, ws->pk_tortoise, n, nwords);
    }

    /* Phase 2: Find mu */
    memcpy(tortoise, init, bytes);
    memcpy(hare, init, bytes);
    for (int64_t i = 0; i < lam; ++i) {
        step_ca_once(kind, hare, w, h, tmp);
        int64_t *swap = hare; hare = tmp; tmp = swap;
        steps_taken++;
    }
    int64_t mu = 0;
    while (!(tortoise[0] == hare[0] && memcmp(tortoise, hare, bytes) == 0)) {
        step_ca_once(kind, tortoise, w, h, tmp);
        { int64_t *swap = tortoise; tortoise = tmp; tmp = swap; }
        step_ca_once(kind, hare, w, h, tmp);
        { int64_t *swap = hare; hare = tmp; tmp = swap; }
        steps_taken += 2;
        mu++;
    }

    /* Independent exact verification across full period lam (bit-packed for binary rules) */
    memcpy(tmp, tortoise, bytes);
    for (int64_t i = 0; i < lam; ++i) {
        step_ca_once(kind, tmp, w, h, chk);
        int64_t *swap = tmp; tmp = chk; chk = swap;
        steps_taken++;
    }
    if (kind <= 4) {
        s3_c11_pack_bits_u64(tortoise, ws->pk_tortoise, n, nwords);
        s3_c11_pack_bits_u64(tmp, ws->pk_hare, n, nwords);
        if (memcmp(ws->pk_tortoise, ws->pk_hare, (size_t)nwords * sizeof(uint64_t)) != 0 ||
            memcmp(tmp, tortoise, bytes) != 0) {
            return -2;
        }
    } else if (memcmp(tmp, tortoise, bytes) != 0) {
        return -2;
    }

    int64_t t_exec0 = now_ns();
    *out_ver_ns = t_exec0 - t_ver0;

    if (steps <= mu) {
        memcpy(hare, init, bytes);
        for (int64_t i = 0; i < steps; ++i) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
    } else {
        int64_t rem = (steps - mu) % lam;
        memcpy(hare, tortoise, bytes);
        for (int64_t i = 0; i < rem; ++i) {
            step_ca_once(kind, hare, w, h, tmp);
            int64_t *swap = hare; hare = tmp; tmp = swap;
            steps_taken++;
        }
        memcpy(out_state, hare, bytes);
    }
    *out_mu = mu;
    *out_lam = lam;
    *out_steps_taken = steps_taken;
    *out_found = 1;
    *out_exec_ns = now_ns() - t_exec0;
    return 0;
}

int32_t s3_c11_ws_brent_ca_packed_bits(
    S3CAWorkspace *ws,
    int32_t kind,
    const uint64_t *init_words,
    int32_t w,
    int32_t h,
    int64_t steps,
    int64_t budget,
    uint64_t *out_words,
    int64_t *out_mu,
    int64_t *out_lam,
    int64_t *out_steps_taken,
    int32_t *out_found,
    int64_t *out_disc_ns,
    int64_t *out_ver_ns,
    int64_t *out_exec_ns
) {
    if (!ws || kind < 0 || kind > 4 || w <= 0 || h <= 0 || steps < 0 || budget < 0) return -1;
    int64_t n = (int64_t)w * (int64_t)h;
    int64_t nwords = (n + 63) / 64;
    if (s3_c11_ws_ensure(ws, n) != 0) return -1;
    s3_c11_unpack_bits_u64(init_words, ws->unpacked_io, n);
    int32_t rc = s3_c11_ws_brent_ca(
        ws, kind, ws->unpacked_io, w, h, steps, budget, ws->unpacked_io,
        out_mu, out_lam, out_steps_taken, out_found, out_disc_ns, out_ver_ns, out_exec_ns
    );
    if (rc != 0) return rc;
    s3_c11_pack_bits_u64(ws->unpacked_io, out_words, n, nwords);
    return 0;
}

int64_t s3_c11_scalar_affine_mod(int64_t a, int64_t b, int64_t x0, int64_t mod, uint64_t steps) {
    if (mod <= 0) return -1;
    __int128 m = (__int128)mod;
    __int128 res_a = 1 % m, res_b = 0;
    __int128 cur_a = ((__int128)a % m + m) % m;
    __int128 cur_b = ((__int128)b % m + m) % m;
    uint64_t rem = steps;
    while (rem > 0) {
        if (rem & 1ULL) {
            res_b = (cur_a * res_b + cur_b) % m;
            res_a = (cur_a * res_a) % m;
        }
        rem >>= 1;
        if (rem > 0) {
            cur_b = (cur_a * cur_b + cur_b) % m;
            cur_a = (cur_a * cur_a) % m;
        }
    }
    __int128 x_norm = ((__int128)x0 % m + m) % m;
    return (int64_t)((res_a * x_norm + res_b) % m);
}
"""


class NativePredictiveLibrary:
    """Lazy-compiled C11 native predictive compute shared library wrapper."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc is required for NativePredictiveLibrary")
        src_hash = hashlib.sha256(_C11_SOURCE.encode("utf-8")).hexdigest()[:16]
        base_dir = cache_dir or (Path(tempfile.gettempdir()) / "s3_predictive_c11_cache")
        base_dir.mkdir(parents=True, exist_ok=True)
        c_path = base_dir / f"s3_pred_{src_hash}.c"
        so_path = base_dir / f"libs3_pred_{src_hash}.so"
        if not so_path.exists():
            c_path.write_text(_C11_SOURCE, encoding="utf-8")
            subprocess.run(
                [gcc, "-O3", "-std=c11", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
                check=True,
            )
        self._lib = ctypes.CDLL(str(so_path))
        self.so_path = so_path
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        i64_p = ctypes.POINTER(ctypes.c_int64)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)

        self._lib.s3_c11_conventional_ca.argtypes = [
            ctypes.c_int32, i64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, i64_p, i64_p
        ]
        self._lib.s3_c11_conventional_ca.restype = ctypes.c_int32

        self._lib.s3_c11_brent_ca.argtypes = [
            ctypes.c_int32, i64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
            i64_p, i64_p, i64_p, i64_p, i32_p, i64_p, i64_p, i64_p,
        ]
        self._lib.s3_c11_brent_ca.restype = ctypes.c_int32

        self._lib.s3_c11_gf2_fast_forward.argtypes = [
            u64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, u64_p, i64_p
        ]
        self._lib.s3_c11_gf2_fast_forward.restype = ctypes.c_int32

        self._lib.s3_c11_scalar_affine_mod.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64
        ]
        self._lib.s3_c11_scalar_affine_mod.restype = ctypes.c_int64

    def _ensure_ws(self) -> int:
        if getattr(self, "_ws_ptr", None) is not None:
            return self._ws_ptr
        i64_ptr = ctypes.POINTER(ctypes.c_int64)
        u64_ptr = ctypes.POINTER(ctypes.c_uint64)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)
        c_create = self._lib.s3_c11_ws_create
        c_create.argtypes = []
        c_create.restype = ctypes.c_void_p

        c_destroy = self._lib.s3_c11_ws_destroy
        c_destroy.argtypes = [ctypes.c_void_p]
        c_destroy.restype = None

        c_stats = self._lib.s3_c11_ws_stats
        c_stats.argtypes = [ctypes.c_void_p, u64_ptr, u64_ptr, i64_ptr, i64_ptr]
        c_stats.restype = None

        c_conv = self._lib.s3_c11_ws_conventional_ca
        c_conv.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, i64_ptr, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int64, i64_ptr, i64_ptr,
        ]
        c_conv.restype = ctypes.c_int32

        c_brent = self._lib.s3_c11_ws_brent_ca
        c_brent.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, i64_ptr, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int64, ctypes.c_int64, i64_ptr,
            i64_ptr, i64_ptr, i64_ptr, i32_ptr, i64_ptr, i64_ptr, i64_ptr,
        ]
        c_brent.restype = ctypes.c_int32

        c_brent_pk = self._lib.s3_c11_ws_brent_ca_packed_bits
        c_brent_pk.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, u64_ptr, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int64, ctypes.c_int64, u64_ptr,
            i64_ptr, i64_ptr, i64_ptr, i32_ptr, i64_ptr, i64_ptr, i64_ptr,
        ]
        c_brent_pk.restype = ctypes.c_int32

        ws_ptr = c_create()
        if not ws_ptr:
            raise MemoryError("Failed to allocate C11 CA workspace")
        self._ws_destroy_fn = c_destroy
        self._ws_ptr = int(ws_ptr)
        return self._ws_ptr

    def __del__(self) -> None:
        ws_ptr = getattr(self, "_ws_ptr", None)
        destroy_fn = getattr(self, "_ws_destroy_fn", None)
        if ws_ptr and destroy_fn is not None:
            try:
                destroy_fn(ws_ptr)
            except Exception:
                pass
            self._ws_ptr = None

    def workspace_stats(self) -> dict[str, int]:
        ws_ptr = self._ensure_ws()
        allocs = ctypes.c_uint64(0)
        warm = ctypes.c_uint64(0)
        cap_cells = ctypes.c_int64(0)
        cap_words = ctypes.c_int64(0)
        self._lib.s3_c11_ws_stats(
            ws_ptr, ctypes.byref(allocs), ctypes.byref(warm), ctypes.byref(cap_cells), ctypes.byref(cap_words)
        )
        return {
            "alloc_count": int(allocs.value),
            "warm_reuse_count": int(warm.value),
            "cap_cells": int(cap_cells.value),
            "cap_words": int(cap_words.value),
        }

    @staticmethod
    def _bind_i64_input(initial_state: Sequence[int] | array, n: int) -> tuple[array, Any]:
        if isinstance(initial_state, array) and initial_state.typecode == "q" and len(initial_state) == n:
            try:
                return initial_state, (ctypes.c_int64 * n).from_buffer(initial_state)
            except (TypeError, BufferError):
                pass
        in_arr = array("q", initial_state)
        if len(in_arr) != n:
            raise ValueError(f"Expected {n} cells, got {len(in_arr)}")
        return in_arr, (ctypes.c_int64 * n).from_buffer(in_arr)

    @staticmethod
    def _alloc_i64_output(n: int) -> tuple[array, Any]:
        out_arr = array("q", b"\x00" * (n * 8))
        return out_arr, (ctypes.c_int64 * n).from_buffer(out_arr)

    def run_conventional_ca(
        self, kind_name: str, initial_state: Sequence[int] | array, width: int, height: int, steps: int
    ) -> tuple[array, int]:
        ws_ptr = self._ensure_ws()
        kind = CA_KIND_MAP[kind_name]
        n = width * height
        _in_keep, in_buf = self._bind_i64_input(initial_state, n)
        out_arr, out_buf = self._alloc_i64_output(n)
        ns = ctypes.c_int64(0)
        rc = self._lib.s3_c11_ws_conventional_ca(ws_ptr, kind, in_buf, width, height, steps, out_buf, ctypes.byref(ns))
        if rc != 0:
            raise RuntimeError(f"C11 conventional CA failed with rc={rc}")
        return out_arr, int(ns.value)

    def run_brent_ca(
        self,
        kind_name: str,
        initial_state: Sequence[int] | array,
        width: int,
        height: int,
        steps: int,
        *,
        discovery_step_budget: int = 20_000,
    ) -> PredictiveExecutionResult:
        t0 = time.perf_counter_ns()
        ws_ptr = self._ensure_ws()
        kind = CA_KIND_MAP[kind_name]
        n = width * height
        _in_keep, in_buf = self._bind_i64_input(initial_state, n)
        out_arr, out_buf = self._alloc_i64_output(n)
        mu = ctypes.c_int64(0)
        lam = ctypes.c_int64(0)
        steps_taken = ctypes.c_int64(0)
        found = ctypes.c_int32(0)
        disc_ns = ctypes.c_int64(0)
        ver_ns = ctypes.c_int64(0)
        exec_ns = ctypes.c_int64(0)
        rc = self._lib.s3_c11_ws_brent_ca(
            ws_ptr, kind, in_buf, width, height, steps, discovery_step_budget,
            out_buf, ctypes.byref(mu), ctypes.byref(lam), ctypes.byref(steps_taken),
            ctypes.byref(found), ctypes.byref(disc_ns), ctypes.byref(ver_ns), ctypes.byref(exec_ns),
        )
        if rc != 0:
            raise RuntimeError(f"C11 brent CA failed with rc={rc}")
        t1 = time.perf_counter_ns()
        is_found = found.value == 1
        st_taken = int(steps_taken.value)
        ws_info = self.workspace_stats()
        return PredictiveExecutionResult(
            final_state=out_arr,
            steps_requested=steps,
            steps_executed_conventionally=st_taken,
            accelerated=bool(is_found and steps > st_taken),
            certificate=PredictiveCertificate(
                method_used="c11_cycle_jump_brent" if is_found else "c11_conventional_fallback",
                known_literature_basis="Compiled C11 -O3 Brent (1980) resident workspace with exact witness",
                soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS" if is_found else "CONVENTIONAL_FALLBACK",
                details={
                    "kind": kind_name,
                    "mu": int(mu.value),
                    "lambda": int(lam.value),
                    "backend": "c11_native_resident_ws",
                    "discovery_step_budget": discovery_step_budget,
                    "c11_kernel_ns": int(disc_ns.value + ver_ns.value + exec_ns.value),
                    "workspace_alloc_count": ws_info["alloc_count"],
                    "workspace_warm_reuses": ws_info["warm_reuse_count"],
                },
            ),
            discovery_ns=int(disc_ns.value),
            verification_ns=int(ver_ns.value),
            execution_ns=int(exec_ns.value),
            total_ns=t1 - t0,
            fallback_reason=None if is_found else ("ZERO_STEPS" if steps == 0 else "NO_CYCLE_WITHIN_BUDGET"),
        )

    def run_brent_ca_packed(
        self,
        kind_name: str,
        initial_words: Sequence[int] | array,
        width: int,
        height: int,
        steps: int,
        *,
        discovery_step_budget: int = 20_000,
    ) -> PredictiveExecutionResult:
        """Execute binary CA Brent cycle detection directly over uint64 bit-packed state buffers."""
        t0 = time.perf_counter_ns()
        ws_ptr = self._ensure_ws()
        kind = CA_KIND_MAP[kind_name]
        n = width * height
        nwords = (n + 63) // 64
        if isinstance(initial_words, array) and initial_words.typecode == "Q" and len(initial_words) == nwords:
            in_keep = initial_words
        else:
            in_keep = array("Q", initial_words)
            if len(in_keep) != nwords:
                raise ValueError(f"Expected {nwords} uint64 words, got {len(in_keep)}")
        in_buf = (ctypes.c_uint64 * nwords).from_buffer(in_keep)
        out_words = array("Q", b"\x00" * (nwords * 8))
        out_buf = (ctypes.c_uint64 * nwords).from_buffer(out_words)
        mu = ctypes.c_int64(0)
        lam = ctypes.c_int64(0)
        steps_taken = ctypes.c_int64(0)
        found = ctypes.c_int32(0)
        disc_ns = ctypes.c_int64(0)
        ver_ns = ctypes.c_int64(0)
        exec_ns = ctypes.c_int64(0)
        rc = self._lib.s3_c11_ws_brent_ca_packed_bits(
            ws_ptr, kind, in_buf, width, height, steps, discovery_step_budget,
            out_buf, ctypes.byref(mu), ctypes.byref(lam), ctypes.byref(steps_taken),
            ctypes.byref(found), ctypes.byref(disc_ns), ctypes.byref(ver_ns), ctypes.byref(exec_ns),
        )
        if rc != 0:
            raise RuntimeError(f"C11 packed brent CA failed with rc={rc}")
        t1 = time.perf_counter_ns()
        is_found = found.value == 1
        st_taken = int(steps_taken.value)
        ws_info = self.workspace_stats()
        return PredictiveExecutionResult(
            final_state=out_words,
            steps_requested=steps,
            steps_executed_conventionally=st_taken,
            accelerated=bool(is_found and steps > st_taken),
            certificate=PredictiveCertificate(
                method_used="c11_cycle_jump_brent_packed" if is_found else "c11_conventional_fallback_packed",
                known_literature_basis="Compiled C11 -O3 bit-packed Brent (1980) resident workspace",
                soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS" if is_found else "CONVENTIONAL_FALLBACK",
                details={
                    "kind": kind_name,
                    "mu": int(mu.value),
                    "lambda": int(lam.value),
                    "backend": "c11_native_resident_ws_packed",
                    "state_encoding": "uint64_bitpacked",
                    "discovery_step_budget": discovery_step_budget,
                    "c11_kernel_ns": int(disc_ns.value + ver_ns.value + exec_ns.value),
                    "workspace_alloc_count": ws_info["alloc_count"],
                    "workspace_warm_reuses": ws_info["warm_reuse_count"],
                },
            ),
            discovery_ns=int(disc_ns.value),
            verification_ns=int(ver_ns.value),
            execution_ns=int(exec_ns.value),
            total_ns=t1 - t0,
            fallback_reason=None if is_found else ("ZERO_STEPS" if steps == 0 else "NO_CYCLE_WITHIN_BUDGET"),
        )

    def run_gf2_fast_forward(
        self, initial_state: Sequence[int] | array, rule: int, steps: int, *, boundary: str = "fixed_zero"
    ) -> tuple[array, int]:
        w = len(initial_state)
        nwords = (w + 63) // 64
        in_words = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
        for i, bit in enumerate(initial_state):
            if bit & 1:
                in_words[i >> 6] |= 1 << (i & 63)
        out_words = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
        ns = ctypes.c_int64(0)
        rc = self._lib.s3_c11_gf2_fast_forward(
            in_words, w, rule, 1 if boundary == "periodic" else 0, steps, out_words, ctypes.byref(ns)
        )
        if rc != 0:
            raise RuntimeError(f"C11 GF(2) failed with rc={rc}")
        out = array("q", (((out_words[i >> 6] >> (i & 63)) & 1) for i in range(w)))
        return out, int(ns.value)

    def run_gf2_circulant_fast_forward(
        self, initial_state: Sequence[int] | array, rule: int, steps: int
    ) -> tuple[array, int]:
        """Execute periodic GF(2) CA {60, 90, 102, 150} via C11 F2[x]/(x^W - 1) ring exponentiation."""
        fn = self._lib.s3_c11_gf2_circulant_fast_forward
        if not getattr(fn, "_s3_bound", False):
            u64_ptr = ctypes.POINTER(ctypes.c_uint64)
            fn.argtypes = [
                u64_ptr,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_uint64,
                u64_ptr,
                ctypes.POINTER(ctypes.c_int64),
            ]
            fn.restype = ctypes.c_int32
            fn._s3_bound = True
        w = len(initial_state)
        in_words = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
        for i, bit in enumerate(initial_state):
            if bit & 1:
                in_words[i >> 6] |= 1 << (i & 63)
        out_words = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
        ns = ctypes.c_int64(0)
        rc = fn(in_words, w, rule, steps, out_words, ctypes.byref(ns))
        if rc != 0:
            raise RuntimeError(f"C11 GF(2) circulant failed with rc={rc}")
        out = array("q", (((out_words[i >> 6] >> (i & 63)) & 1) for i in range(w)))
        return out, int(ns.value)

    def run_scalar_affine_mod(self, a: int, b: int, x0: int, mod: int, steps: int) -> int:
        return int(self._lib.s3_c11_scalar_affine_mod(a, b, x0, mod, steps))


_CACHED_LIB: NativePredictiveLibrary | None = None


def get_native_predictive_library() -> NativePredictiveLibrary:
    global _CACHED_LIB
    if _CACHED_LIB is None:
        _CACHED_LIB = NativePredictiveLibrary()
    return _CACHED_LIB

