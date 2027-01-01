"""Native S3 vs C11 GCC -O3 vs Python Kernel Runner for Collective Dynamics."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS
from bootstrap.s3.ffi import build_shared_library_from_compilation
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

CHUNK_SIZE = 200_000
_KERNELS_S3_PATH = Path(__file__).resolve().parents[2] / "examples" / "psychohistory" / "collective_kernels.s3"

_C11_KERNELS_SRC = r"""
#include <stdint.h>

static inline int64_t sanitize_seed31(int64_t s) {
    if (s <= 0) return 246353424LL;
    int64_t masked = s & 2147483647LL;
    return masked <= 0 ? 246353424LL : masked;
}

static inline int64_t lookup_glauber_ppm(int64_t h_eff_ppm, const int64_t *lut) {
    int64_t idx = (h_eff_ppm + 4000000LL) / 31250LL;
    if (idx < 0) idx = 0;
    else if (idx > 256) idx = 256;
    return lut[idx];
}

int64_t step_independent_agents(
    int64_t *states,
    int64_t _states_len,
    int64_t n,
    int64_t seed,
    int64_t p_up_ppm,
    int64_t turnover_ppm,
    const int64_t *lut,
    int64_t _lut_len
) {
    (void)_states_len;
    (void)_lut_len;
    (void)lut;
    int64_t rng = sanitize_seed31(seed);
    int64_t sum_spin = 0;
    for (int64_t i = 0; i < n; ++i) {
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_turn = ((rng & 1048575LL) * 1000000LL) >> 20;
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_draw = ((rng & 1048575LL) * 1000000LL) >> 20;
        int64_t cur = states[i];
        if (u_turn < turnover_ppm) {
            cur = (u_draw < p_up_ppm) ? 1LL : -1LL;
        }
        states[i] = cur;
        sum_spin += cur;
    }
    return sum_spin;
}

int64_t step_curie_weiss_meanfield(
    int64_t *states,
    int64_t _states_len,
    int64_t n,
    int64_t seed,
    int64_t coupling_ppm,
    int64_t ext_field_ppm,
    int64_t mean_spin_ppm,
    int64_t turnover_ppm,
    const int64_t *lut,
    int64_t _lut_len
) {
    (void)_states_len;
    (void)_lut_len;
    int64_t h_eff = (coupling_ppm * mean_spin_ppm) / 1000000LL + ext_field_ppm;
    int64_t p_up = lookup_glauber_ppm(h_eff, lut);
    int64_t rng = sanitize_seed31(seed);
    int64_t sum_spin = 0;
    for (int64_t i = 0; i < n; ++i) {
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_turn = ((rng & 1048575LL) * 1000000LL) >> 20;
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_draw = ((rng & 1048575LL) * 1000000LL) >> 20;
        int64_t cur = states[i];
        if (u_turn < turnover_ppm) {
            cur = (u_draw < p_up) ? 1LL : -1LL;
        }
        states[i] = cur;
        sum_spin += cur;
    }
    return sum_spin;
}

int64_t step_ring_k4_chunk(
    const int64_t *src_states,
    int64_t _src_len,
    int64_t *dst_states,
    int64_t _dst_len,
    int64_t total_n,
    int64_t start_idx,
    int64_t end_idx,
    int64_t seed,
    int64_t coupling_ppm,
    int64_t ext_field_ppm,
    int64_t turnover_ppm,
    const int64_t *lut,
    int64_t _lut_len
) {
    (void)_src_len;
    (void)_dst_len;
    (void)_lut_len;
    if (total_n < 4) return 0;
    int64_t rng = sanitize_seed31(seed);
    int64_t sum_spin = 0;
    for (int64_t i = start_idx; i < end_idx; ++i) {
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_turn = ((rng & 1048575LL) * 1000000LL) >> 20;
        rng = (rng ^ (rng << 13)) & 2147483647LL;
        rng = rng ^ (rng >> 17);
        rng = (rng ^ (rng << 5)) & 2147483647LL;
        int64_t u_draw = ((rng & 1048575LL) * 1000000LL) >> 20;
        int64_t cur = src_states[i];
        if (u_turn < turnover_ppm) {
            int64_t m2 = i - 2; if (m2 < 0) m2 += total_n;
            int64_t m1 = i - 1; if (m1 < 0) m1 += total_n;
            int64_t p1 = i + 1; if (p1 >= total_n) p1 -= total_n;
            int64_t p2 = i + 2; if (p2 >= total_n) p2 -= total_n;
            int64_t nbr_ppm = (src_states[m2] + src_states[m1] + src_states[p1] + src_states[p2]) * 250000LL;
            int64_t h_eff = (coupling_ppm * nbr_ppm) / 1000000LL + ext_field_ppm;
            int64_t p_up = lookup_glauber_ppm(h_eff, lut);
            cur = (u_draw < p_up) ? 1LL : -1LL;
        }
        dst_states[i] = cur;
        sum_spin += cur;
    }
    return sum_spin;
}
"""


def build_glauber_lut() -> tuple[int, ...]:
    """Build exact 257-entry sigmoid Glauber LUT in millionths spanning [-4.0, +4.0]."""
    return tuple(
        int(round(1_000_000.0 / (1.0 + math.exp(-2.0 * (-4.0 + idx * 0.03125)))))
        for idx in range(257)
    )


def sanitize_seed31(s: int) -> int:
    if s <= 0:
        return 246353424
    masked = s & 0x7FFFFFFF
    return 246353424 if masked <= 0 else masked


def chunk_seed(base_seed: int, chunk_idx: int) -> int:
    mixed = (base_seed ^ (chunk_idx * 0x45D9F3B)) & 0x7FFFFFFF
    return sanitize_seed31(mixed)


@dataclass(slots=True)
class BackendArtifacts:
    """Loaded native shared libraries for S3 O1 and C11 GCC -O3 comparison."""

    work_dir: Path
    s3_so_path: Path
    c11_so_path: Path
    s3_lib: ctypes.CDLL
    c11_lib: ctypes.CDLL
    lut_c: ctypes.Array[ctypes.c_int64]
    lut_py: tuple[int, ...]


_CACHED_BACKENDS: BackendArtifacts | None = None


def _bind_lib_functions(lib: ctypes.CDLL) -> None:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    i64 = ctypes.c_int64

    lib.step_independent_agents.argtypes = [i64_p, i64, i64, i64, i64, i64, i64_p, i64]
    lib.step_independent_agents.restype = i64

    lib.step_curie_weiss_meanfield.argtypes = [i64_p, i64, i64, i64, i64, i64, i64, i64, i64_p, i64]
    lib.step_curie_weiss_meanfield.restype = i64

    lib.step_ring_k4_chunk.argtypes = [i64_p, i64, i64_p, i64, i64, i64, i64, i64, i64, i64, i64, i64_p, i64]
    lib.step_ring_k4_chunk.restype = i64


def compile_native_backends(work_dir: Path | None = None) -> BackendArtifacts:
    """Compile S3 kernels (O1, scientific 50M budget) and GCC -O3 C11 baseline to .so."""
    global _CACHED_BACKENDS
    if work_dir is None and _CACHED_BACKENDS is not None and _CACHED_BACKENDS.s3_so_path.exists():
        return _CACHED_BACKENDS

    target_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="s3_psy_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    s3_so = target_dir / "s3_collective_kernels.so"
    c_src = target_dir / "c11_collective_kernels.c"
    c_so = target_dir / "c11_collective_kernels.so"

    src_text = _KERNELS_S3_PATH.read_text(encoding="utf-8")
    comp = compile_source(src_text, optimization=OptimizationLevel.O1)
    build_shared_library_from_compilation(
        comp,
        s3_so,
        max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS,
    )

    c_src.write_text(_C11_KERNELS_SRC, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(c_so)],
        check=True,
    )

    s3_lib = ctypes.CDLL(str(s3_so))
    c11_lib = ctypes.CDLL(str(c_so))
    _bind_lib_functions(s3_lib)
    _bind_lib_functions(c11_lib)

    lut_py = build_glauber_lut()
    lut_c = (ctypes.c_int64 * len(lut_py))(*lut_py)
    artifacts = BackendArtifacts(
        work_dir=target_dir,
        s3_so_path=s3_so,
        c11_so_path=c_so,
        s3_lib=s3_lib,
        c11_lib=c11_lib,
        lut_c=lut_c,
        lut_py=lut_py,
    )
    if work_dir is None:
        _CACHED_BACKENDS = artifacts
    return artifacts


def step_independent_c(
    lib: ctypes.CDLL,
    lut_c: ctypes.Array[ctypes.c_int64],
    arr: ctypes.Array[ctypes.c_int64],
    n: int,
    seed: int,
    p_up_ppm: int,
    turnover_ppm: int,
) -> int:
    fn = lib.step_independent_agents
    base = ctypes.addressof(arr)
    total = 0
    off = 0
    chunk_idx = 0
    while off < n:
        c = min(CHUNK_SIZE, n - off)
        ptr = ctypes.cast(base + off * 8, ctypes.POINTER(ctypes.c_int64))
        total += int(fn(ptr, c, c, chunk_seed(seed, chunk_idx), p_up_ppm, turnover_ppm, lut_c, 257))
        off += c
        chunk_idx += 1
    return total


def step_curie_weiss_c(
    lib: ctypes.CDLL,
    lut_c: ctypes.Array[ctypes.c_int64],
    arr: ctypes.Array[ctypes.c_int64],
    n: int,
    seed: int,
    coupling_ppm: int,
    ext_field_ppm: int,
    mean_spin_ppm: int,
    turnover_ppm: int,
) -> int:
    fn = lib.step_curie_weiss_meanfield
    base = ctypes.addressof(arr)
    total = 0
    off = 0
    chunk_idx = 0
    while off < n:
        c = min(CHUNK_SIZE, n - off)
        ptr = ctypes.cast(base + off * 8, ctypes.POINTER(ctypes.c_int64))
        total += int(
            fn(
                ptr,
                c,
                c,
                chunk_seed(seed, chunk_idx),
                coupling_ppm,
                ext_field_ppm,
                mean_spin_ppm,
                turnover_ppm,
                lut_c,
                257,
            )
        )
        off += c
        chunk_idx += 1
    return total


def step_ring_k4_c(
    lib: ctypes.CDLL,
    lut_c: ctypes.Array[ctypes.c_int64],
    src_arr: ctypes.Array[ctypes.c_int64],
    dst_arr: ctypes.Array[ctypes.c_int64],
    n: int,
    seed: int,
    coupling_ppm: int,
    ext_field_ppm: int,
    turnover_ppm: int,
) -> int:
    fn = lib.step_ring_k4_chunk
    total = 0
    off = 0
    chunk_idx = 0
    while off < n:
        end = min(n, off + CHUNK_SIZE)
        total += int(
            fn(
                src_arr,
                n,
                dst_arr,
                n,
                n,
                off,
                end,
                chunk_seed(seed, chunk_idx),
                coupling_ppm,
                ext_field_ppm,
                turnover_ppm,
                lut_c,
                257,
            )
        )
        off = end
        chunk_idx += 1
    return total
