"""Tests for S3 Collective Dynamics Engine V1, Prediction, Unknown Routing & H1-H6."""

from __future__ import annotations

from bootstrap.s3 import OptimizationLevel, compile_source
from labs.psychohistory import (
    CollectiveSimConfig,
    StrategyDecision,
    benchmark_checkpoint_compression,
    classify_and_route_unknown_series,
    compile_native_backends,
    evaluate_forecasters,
    evaluate_hypotheses_h1_to_h6,
    run_collective_simulation,
)


def test_collective_kernels_python_s3_c11_bit_parity() -> None:
    art = compile_native_backends()
    for model in ("independent", "curie_weiss", "ring_k4", "regime_shock"):
        base = dict(
            model=model,
            n_agents=640,
            steps=12,
            seed=4242,
            coupling_j=0.75,
            ext_field=0.05,
            shock_prob=0.15,
            shock_amp=0.60,
        )
        t_py = run_collective_simulation(CollectiveSimConfig(backend="python", **base))
        t_s3 = run_collective_simulation(CollectiveSimConfig(backend="s3_native", **base), artifacts=art)
        t_c11 = run_collective_simulation(CollectiveSimConfig(backend="c11_gcc_o3", **base), artifacts=art)

        assert t_s3.magnetization == t_py.magnetization
        assert t_c11.magnetization == t_py.magnetization
        assert t_s3.final_sample_states == t_py.final_sample_states
        assert t_c11.final_sample_states == t_py.final_sample_states


def test_congestion_and_erdos_renyi_and_checkpoint_compression() -> None:
    t_er = run_collective_simulation(
        CollectiveSimConfig(model="erdos_renyi", n_agents=400, steps=15, coupling_j=0.9, backend="python")
    )
    assert len(t_er.magnetization) == 16
    assert all(-1.0 <= m <= 1.0 for m in t_er.magnetization)

    t_cg = run_collective_simulation(
        CollectiveSimConfig(model="congestion", n_agents=400, steps=20, ext_field=0.4, backend="python")
    )
    assert len(t_cg.magnetization) == 21
    assert any(r == 1 for r in t_cg.regime_trace)

    comp = benchmark_checkpoint_compression(n_agents=20_000, seed=7, bias=0.8)
    assert comp["sha256_verified"] is True
    assert comp["compression_ratio_vs_i64"] > 10.0


def test_statistical_predictor_oos_and_5way_unknown_routing() -> None:
    art = compile_native_backends()

    # 1. Weakly coupled collective macro -> STATISTICAL_FORECAST + out-of-sample comparison
    weak = run_collective_simulation(
        CollectiveSimConfig(
            model="curie_weiss",
            n_agents=8000,
            steps=90,
            coupling_j=0.40,
            ext_field=0.15,
            turnover=0.60,
            seed=77,
            backend="s3_native",
        ),
        artifacts=art,
    )
    cmp_rep = evaluate_forecasters(weak.magnetization, series_name="weak_abm", horizon=1, coupling_j=0.40, ext_field=0.15)
    names = {e.model_name for e in cmp_rep.evaluations}
    assert {
        "naive_persistence",
        "historical_mean",
        "linear_trend",
        "ar_3",
        "markov_regime",
        "kalman_state_space",
        "monte_carlo_bootstrap",
        "mean_field_closure",
    } <= names
    for ev in cmp_rep.evaluations:
        assert 0.0 <= ev.prediction_interval_coverage <= 1.0
        assert 0.0 <= ev.calibration_error <= 0.90

    a_stat = classify_and_route_unknown_series(weak.magnetization, series_name="weak_abm")
    assert a_stat.decision == StrategyDecision.STATISTICAL_FORECAST

    # 2. Shocked regime shift -> MONTE_CARLO_SIMULATION
    shock = run_collective_simulation(
        CollectiveSimConfig(
            model="regime_shock",
            n_agents=5000,
            steps=90,
            coupling_j=0.50,
            shock_prob=0.06,
            shock_amp=1.20,
            p_calm_to_stress=0.04,
            p_stress_to_calm=0.10,
            seed=99,
            backend="s3_native",
        ),
        artifacts=art,
    )
    a_mc = classify_and_route_unknown_series(shock.magnetization, series_name="shock_abm")
    assert a_mc.decision == StrategyDecision.MONTE_CARLO_SIMULATION

    # 3. Chaotic logistic map r=3.9 -> CONVENTIONAL_SIMULATION (even when blind!)
    x = 0.217
    chaos: list[float] = []
    for _ in range(90):
        x = 3.9 * x * (1.0 - x)
        chaos.append(x)
    a_chaos = classify_and_route_unknown_series(chaos, series_name="chaotic_logistic")
    assert a_chaos.decision == StrategyDecision.CONVENTIONAL_SIMULATION

    # 4. Short trace -> INSUFFICIENT_EVIDENCE
    a_short = classify_and_route_unknown_series([0.1, 0.2, 0.15, 0.3], series_name="tiny_trace")
    assert a_short.decision == StrategyDecision.INSUFFICIENT_EVIDENCE

    # 5. Formal IR proof -> EXACT_FAST_FORWARD; unproved empirical periodic trace -> NOT EXACT_FAST_FORWARD
    aff_src = """
export fn sum_seq(n: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < n:
        s = s + 2 * i + 1
        i = i + 1
    return s
fn main() -> i64:
    return sum_seq(5)
"""
    comp_ir = compile_source(aff_src, OptimizationLevel.O1)
    a_exact = classify_and_route_unknown_series(
        [k * k for k in range(40)],
        series_name="aff_seq",
        ir_module=comp_ir.ir,
        fn_name="sum_seq",
    )
    assert a_exact.decision == StrategyDecision.EXACT_FAST_FORWARD

    periodic_seq = [float((k * 3) % 7) for k in range(50)]
    a_per = classify_and_route_unknown_series(periodic_seq, series_name="empirical_mod_7")
    assert a_per.decision != StrategyDecision.EXACT_FAST_FORWARD


def test_hypotheses_h1_to_h6_and_negative_controls() -> None:
    art = compile_native_backends()
    res = evaluate_hypotheses_h1_to_h6(artifacts=art, seeds=(11, 22, 33, 44, 55), scale_ns=(100, 1_000, 10_000))
    by_id = {r.hypothesis_id: r for r in res}
    assert len(by_id) == 6
    for hid, item in by_id.items():
        assert item.status == "CONFIRMED", f"{hid} failed: {item.observed_metrics}"
