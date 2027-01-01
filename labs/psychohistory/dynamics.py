"""S3 Collective Dynamics Simulator (V1): Multi-Model Agent & Macro Trajectories."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import math
import time
from typing import Any
import zlib

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows host fallback
    _resource = None  # type: ignore[assignment]

from labs.psychohistory.native_runner import (
    CHUNK_SIZE,
    BackendArtifacts,
    build_glauber_lut,
    chunk_seed,
    compile_native_backends,
    step_curie_weiss_c,
    step_independent_c,
    step_ring_k4_c,
)


@dataclass(frozen=True, slots=True)
class CollectiveSimConfig:
    """Configuration for one collective agent trajectory simulation."""

    model: str = "curie_weiss"  # independent | curie_weiss | ring_k4 | erdos_renyi | regime_shock | congestion
    n_agents: int = 10_000
    steps: int = 80
    seed: int = 101
    backend: str = "s3_native"  # s3_native | c11_gcc_o3 | python
    coupling_j: float = 0.65
    ext_field: float = 0.05
    p_up: float = 0.55
    turnover: float = 0.60
    initial_bias: float = 0.0
    p_calm_to_stress: float = 0.04
    p_stress_to_calm: float = 0.15
    stress_field_shift: float = -0.55
    shock_prob: float = 0.05
    shock_amp: float = 0.70
    congestion_capacity: float = 0.55
    congestion_penalty: float = 3.0


@dataclass(frozen=True, slots=True)
class SimulationTrajectory:
    """Macro trajectory & performance telemetry produced by a collective run."""

    config: CollectiveSimConfig
    magnetization: tuple[float, ...]
    up_fraction: tuple[float, ...]
    variance_proxy: tuple[float, ...]
    regime_trace: tuple[int, ...]
    shock_trace: tuple[float, ...]
    wall_ms: float
    agent_steps_per_sec: float
    peak_rss_kb: int | None
    final_sample_states: tuple[int, ...]

    @property
    def mean_magnetization(self) -> float:
        return sum(self.magnetization) / max(1, len(self.magnetization))

    @property
    def steady_std_magnetization(self) -> float:
        tail = self.magnetization[len(self.magnetization) // 3 :]
        if len(tail) < 2:
            return 0.0
        mu = sum(tail) / len(tail)
        return math.sqrt(sum((x - mu) ** 2 for x in tail) / len(tail))


def _rss_kb() -> int | None:
    if _resource is None:
        return None
    return int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)


def _step_rng31(r: int) -> int:
    r = (r ^ (r << 13)) & 0x7FFFFFFF
    r = r ^ (r >> 17)
    r = (r ^ (r << 5)) & 0x7FFFFFFF
    return r


def _lut_lookup(h_eff_ppm: int, lut: tuple[int, ...]) -> int:
    # Match integer division toward zero cleanly as in S3/C11
    num = h_eff_ppm + 4_000_000
    idx = int(num / 31_250)
    if idx < 0:
        idx = 0
    elif idx > 256:
        idx = 256
    return lut[idx]


def _py_step_independent(
    states: list[int],
    n: int,
    seed: int,
    p_up_ppm: int,
    turnover_ppm: int,
) -> int:
    total = 0
    off = 0
    cidx = 0
    while off < n:
        end = min(n, off + CHUNK_SIZE)
        rng = chunk_seed(seed, cidx)
        for i in range(off, end):
            rng = _step_rng31(rng)
            u_turn = ((rng & 0xFFFFF) * 1_000_000) >> 20
            rng = _step_rng31(rng)
            u_draw = ((rng & 0xFFFFF) * 1_000_000) >> 20
            cur = states[i]
            if u_turn < turnover_ppm:
                cur = 1 if u_draw < p_up_ppm else -1
            states[i] = cur
            total += cur
        off = end
        cidx += 1
    return total


def _py_step_curie_weiss(
    states: list[int],
    n: int,
    seed: int,
    coupling_ppm: int,
    ext_field_ppm: int,
    mean_spin_ppm: int,
    turnover_ppm: int,
    lut: tuple[int, ...],
) -> int:
    h_eff = int((coupling_ppm * mean_spin_ppm) / 1_000_000) + ext_field_ppm
    p_up = _lut_lookup(h_eff, lut)
    return _py_step_independent(states, n, seed, p_up, turnover_ppm)


def _py_step_ring_k4(
    src: list[int],
    dst: list[int],
    n: int,
    seed: int,
    coupling_ppm: int,
    ext_field_ppm: int,
    turnover_ppm: int,
    lut: tuple[int, ...],
) -> int:
    if n < 4:
        return 0
    total = 0
    off = 0
    cidx = 0
    while off < n:
        end = min(n, off + CHUNK_SIZE)
        rng = chunk_seed(seed, cidx)
        for i in range(off, end):
            rng = _step_rng31(rng)
            u_turn = ((rng & 0xFFFFF) * 1_000_000) >> 20
            rng = _step_rng31(rng)
            u_draw = ((rng & 0xFFFFF) * 1_000_000) >> 20
            cur = src[i]
            if u_turn < turnover_ppm:
                nbr_sum = src[(i - 2) % n] + src[(i - 1) % n] + src[(i + 1) % n] + src[(i + 2) % n]
                nbr_ppm = nbr_sum * 250_000
                h_eff = int((coupling_ppm * nbr_ppm) / 1_000_000) + ext_field_ppm
                p_up = _lut_lookup(h_eff, lut)
                cur = 1 if u_draw < p_up else -1
            dst[i] = cur
            total += cur
        off = end
        cidx += 1
    return total


def _init_states(n: int, seed: int, bias: float) -> list[int]:
    p_pos = max(0.0, min(1.0, 0.5 * (1.0 + bias)))
    thresh = round(p_pos * 1_000_000)
    rng = chunk_seed(seed, 997)
    out = [1] * n
    for i in range(n):
        rng = _step_rng31(rng)
        u = ((rng & 0xFFFFF) * 1_000_000) >> 20
        out[i] = 1 if u < thresh else -1
    return out


def _macro_draw_rng(state: int) -> tuple[int, float]:
    nxt = _step_rng31(state)
    return nxt, (nxt & 0xFFFFFF) / float(1 << 24)


def run_collective_simulation(
    config: CollectiveSimConfig,
    *,
    artifacts: BackendArtifacts | None = None,
) -> SimulationTrajectory:
    """Run one collective agent simulation and record macro observables & timing."""
    n = max(4, int(config.n_agents))
    steps = max(1, int(config.steps))
    coupling_ppm = int(round(config.coupling_j * 1_000_000))
    ext_field_ppm = int(round(config.ext_field * 1_000_000))
    p_up_ppm = int(round(config.p_up * 1_000_000))
    turnover_ppm = int(round(config.turnover * 1_000_000))

    init_list = _init_states(n, config.seed, config.initial_bias)
    cur_sum = sum(init_list)
    mags: list[float] = [cur_sum / float(n)]
    ups: list[float] = [0.5 * (1.0 + mags[0])]
    var_p: list[float] = [1.0 - mags[0] * mags[0]]
    regimes: list[int] = [0]
    shocks: list[float] = [0.0]

    native_mode = config.backend in {"s3_native", "c11_gcc_o3"} and config.model in {
        "independent",
        "curie_weiss",
        "ring_k4",
        "regime_shock",
    }
    lib = None
    lut_c = None
    lut_py = build_glauber_lut()

    if native_mode:
        art = artifacts or compile_native_backends()
        lib = art.s3_lib if config.backend == "s3_native" else art.c11_lib
        lut_c = art.lut_c

    macro_rng = chunk_seed(config.seed, 777)
    regime = 0

    if native_mode and lib is not None and lut_c is not None:
        buf_a = (ctypes.c_int64 * n)(*init_list)
        buf_b = (ctypes.c_int64 * n)(*init_list)
        t0 = time.perf_counter()
        for step in range(steps):
            step_seed = config.seed + (step + 1) * 1009
            if config.model == "independent":
                cur_sum = step_independent_c(lib, lut_c, buf_a, n, step_seed, p_up_ppm, turnover_ppm)
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "curie_weiss":
                mean_ppm = int(round((cur_sum / float(n)) * 1_000_000))
                cur_sum = step_curie_weiss_c(
                    lib, lut_c, buf_a, n, step_seed, coupling_ppm, ext_field_ppm, mean_ppm, turnover_ppm
                )
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "ring_k4":
                cur_sum = step_ring_k4_c(
                    lib, lut_c, buf_a, buf_b, n, step_seed, coupling_ppm, ext_field_ppm, turnover_ppm
                )
                buf_a, buf_b = buf_b, buf_a
                regimes.append(0)
                shocks.append(0.0)
            else:  # regime_shock
                macro_rng, u_reg = _macro_draw_rng(macro_rng)
                if regime == 0 and u_reg < config.p_calm_to_stress:
                    regime = 1
                elif regime == 1 and u_reg < config.p_stress_to_calm:
                    regime = 0
                macro_rng, u_shk = _macro_draw_rng(macro_rng)
                macro_rng, u_sgn = _macro_draw_rng(macro_rng)
                shk = (config.shock_amp if u_sgn >= 0.5 else -config.shock_amp) if u_shk < config.shock_prob else 0.0
                eff_field_ppm = ext_field_ppm + int(
                    round(((config.stress_field_shift if regime == 1 else 0.0) + shk) * 1_000_000)
                )
                mean_ppm = int(round((cur_sum / float(n)) * 1_000_000))
                cur_sum = step_curie_weiss_c(
                    lib, lut_c, buf_a, n, step_seed, coupling_ppm, eff_field_ppm, mean_ppm, turnover_ppm
                )
                regimes.append(regime)
                shocks.append(shk)
            m = cur_sum / float(n)
            mags.append(m)
            ups.append(0.5 * (1.0 + m))
            var_p.append(max(0.0, 1.0 - m * m))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        sample = tuple(int(buf_a[idx]) for idx in range(min(32, n)))
    else:
        src = list(init_list)
        dst = list(init_list)
        er_neighbors: list[tuple[int, int, int, int]] | None = None
        if config.model == "erdos_renyi":
            er_rng = chunk_seed(config.seed, 513)
            er_neighbors = []
            for idx in range(n):
                nbrs: list[int] = []
                for _ in range(4):
                    er_rng = _step_rng31(er_rng)
                    nbrs.append(er_rng % n)
                er_neighbors.append((nbrs[0], nbrs[1], nbrs[2], nbrs[3]))

        t0 = time.perf_counter()
        for step in range(steps):
            step_seed = config.seed + (step + 1) * 1009
            if config.model == "independent":
                cur_sum = _py_step_independent(src, n, step_seed, p_up_ppm, turnover_ppm)
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "curie_weiss":
                mean_ppm = int(round((cur_sum / float(n)) * 1_000_000))
                cur_sum = _py_step_curie_weiss(
                    src, n, step_seed, coupling_ppm, ext_field_ppm, mean_ppm, turnover_ppm, lut_py
                )
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "ring_k4":
                cur_sum = _py_step_ring_k4(
                    src, dst, n, step_seed, coupling_ppm, ext_field_ppm, turnover_ppm, lut_py
                )
                src, dst = dst, src
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "erdos_renyi" and er_neighbors is not None:
                rng = chunk_seed(step_seed, 0)
                cur_sum = 0
                for idx in range(n):
                    rng = _step_rng31(rng)
                    u_turn = ((rng & 0xFFFFF) * 1_000_000) >> 20
                    rng = _step_rng31(rng)
                    u_draw = ((rng & 0xFFFFF) * 1_000_000) >> 20
                    cur = src[idx]
                    if u_turn < turnover_ppm:
                        a, b, c, d = er_neighbors[idx]
                        nbr_ppm = (src[a] + src[b] + src[c] + src[d]) * 250_000
                        h_eff = int((coupling_ppm * nbr_ppm) / 1_000_000) + ext_field_ppm
                        cur = 1 if u_draw < _lut_lookup(h_eff, lut_py) else -1
                    dst[idx] = cur
                    cur_sum += cur
                src, dst = dst, src
                regimes.append(0)
                shocks.append(0.0)
            elif config.model == "congestion":
                up_frac = 0.5 * (1.0 + cur_sum / float(n))
                excess = max(0.0, up_frac - config.congestion_capacity)
                eff_field_ppm = ext_field_ppm - int(round(config.congestion_penalty * excess * 1_000_000))
                p_up_cong = _lut_lookup(eff_field_ppm, lut_py)
                cur_sum = _py_step_independent(src, n, step_seed, p_up_cong, turnover_ppm)
                regimes.append(1 if excess > 0.0 else 0)
                shocks.append(-excess)
            else:  # regime_shock
                macro_rng, u_reg = _macro_draw_rng(macro_rng)
                if regime == 0 and u_reg < config.p_calm_to_stress:
                    regime = 1
                elif regime == 1 and u_reg < config.p_stress_to_calm:
                    regime = 0
                macro_rng, u_shk = _macro_draw_rng(macro_rng)
                macro_rng, u_sgn = _macro_draw_rng(macro_rng)
                shk = (config.shock_amp if u_sgn >= 0.5 else -config.shock_amp) if u_shk < config.shock_prob else 0.0
                eff_field_ppm = ext_field_ppm + int(
                    round(((config.stress_field_shift if regime == 1 else 0.0) + shk) * 1_000_000)
                )
                mean_ppm = int(round((cur_sum / float(n)) * 1_000_000))
                cur_sum = _py_step_curie_weiss(
                    src, n, step_seed, coupling_ppm, eff_field_ppm, mean_ppm, turnover_ppm, lut_py
                )
                regimes.append(regime)
                shocks.append(shk)
            m = cur_sum / float(n)
            mags.append(m)
            ups.append(0.5 * (1.0 + m))
            var_p.append(max(0.0, 1.0 - m * m))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        sample = tuple(src[: min(32, n)])

    throughput = (n * steps) / max(1e-9, dt_ms / 1000.0)
    return SimulationTrajectory(
        config=config,
        magnetization=tuple(mags),
        up_fraction=tuple(ups),
        variance_proxy=tuple(var_p),
        regime_trace=tuple(regimes),
        shock_trace=tuple(shocks),
        wall_ms=dt_ms,
        agent_steps_per_sec=throughput,
        peak_rss_kb=_rss_kb(),
        final_sample_states=sample,
    )


def run_ensemble_simulations(
    base_config: CollectiveSimConfig,
    *,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606),
    artifacts: BackendArtifacts | None = None,
) -> list[SimulationTrajectory]:
    """Run multi-seed ensemble simulations sharing physical & network parameters."""
    from dataclasses import replace

    return [
        run_collective_simulation(replace(base_config, seed=s), artifacts=artifacts)
        for s in seeds
    ]


def benchmark_checkpoint_compression(n_agents: int = 100_000, seed: int = 42, bias: float = 0.7) -> dict[str, Any]:
    """Benchmark lossless bit-packed + zlib checkpoint compression on binary agent states."""
    states = _init_states(n_agents, seed, bias)
    raw_i64_bytes = len(states) * 8
    raw_payload = hashlib.sha256(
        bytes((1 if x > 0 else 0) for x in states)
    ).hexdigest()

    t0 = time.perf_counter()
    # Bit-pack 8 agents/byte ({-1,+1} -> {0,1}) then zlib level 6 lossless frame
    n_bytes = (n_agents + 7) // 8
    packed = bytearray(n_bytes)
    for idx, val in enumerate(states):
        if val > 0:
            packed[idx >> 3] |= 1 << (idx & 7)
    compressed = zlib.compress(bytes(packed), level=6)
    encode_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    unpacked_bytes = zlib.decompress(compressed)
    restored = [
        1 if (unpacked_bytes[idx >> 3] >> (idx & 7)) & 1 else -1
        for idx in range(n_agents)
    ]
    decode_ms = (time.perf_counter() - t1) * 1000.0
    restored_sha = hashlib.sha256(bytes((1 if x > 0 else 0) for x in restored)).hexdigest()
    return {
        "n_agents": n_agents,
        "bias": bias,
        "raw_i64_bytes": raw_i64_bytes,
        "bitpacked_bytes": len(packed),
        "compressed_bytes": len(compressed),
        "compression_ratio_vs_i64": raw_i64_bytes / max(1, len(compressed)),
        "compression_ratio_vs_bitpacked": len(packed) / max(1, len(compressed)),
        "encode_ms": encode_ms,
        "decode_ms": decode_ms,
        "sha256_verified": raw_payload == restored_sha,
    }
