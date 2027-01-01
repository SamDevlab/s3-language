"""Blind Unknown Dynamics Classification, 5-Way Strategy Routing & H1-H6 Verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from labs.psychohistory.dynamics import (
    CollectiveSimConfig,
    run_collective_simulation,
    run_ensemble_simulations,
)
from labs.psychohistory.native_runner import BackendArtifacts
from labs.psychohistory.predictor import evaluate_forecasters


class StrategyDecision:
    """5-way honest computational routing taxonomy for unknown dynamics."""

    EXACT_FAST_FORWARD = "EXACT_FAST_FORWARD"
    STATISTICAL_FORECAST = "STATISTICAL_FORECAST"
    MONTE_CARLO_SIMULATION = "MONTE_CARLO_SIMULATION"
    CONVENTIONAL_SIMULATION = "CONVENTIONAL_SIMULATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True, slots=True)
class UnknownDynamicsAssessment:
    """Blind classification & strategy recommendation without inspecting ground-truth labels."""

    series_name: str
    length: int
    decision: str
    detected_regime: str
    ir_proof_status: str
    empirical_diagnostics: dict[str, float]
    rationale: str


@dataclass(frozen=True, slots=True)
class HypothesisResult:
    """Falsifiable scientific hypothesis & negative control test result."""

    hypothesis_id: str
    statement: str
    null_hypothesis: str
    falsification_criterion: str
    observed_metrics: dict[str, Any]
    status: str  # CONFIRMED | FALSIFIED


def _lag1_autocorr(xs: Sequence[float]) -> float:
    if len(xs) < 4:
        return 0.0
    mu = sum(xs) / len(xs)
    num = sum((xs[i] - mu) * (xs[i - 1] - mu) for i in range(1, len(xs)))
    den = sum((x - mu) ** 2 for x in xs)
    return num / den if den > 1e-12 else 0.0


def _fit_quadratic_vs_linear_r2(xs: Sequence[float]) -> tuple[float, float]:
    """Compare residual MSE of linear AR(1) vs quadratic lag-1 map x_{t+1} = c0 + c1*x + c2*x^2."""
    n = len(xs) - 1
    if n < 8:
        return 1.0, 1.0
    pairs = [(xs[i], xs[i + 1]) for i in range(n)]
    mu_y = sum(y for _, y in pairs) / n
    var_y = sum((y - mu_y) ** 2 for _, y in pairs) / n
    if var_y <= 1e-12:
        return 0.0, 0.0

    # Linear fit
    sx = sum(x for x, _ in pairs)
    sxx = sum(x * x for x, _ in pairs)
    sy = sum(y for _, y in pairs)
    sxy = sum(x * y for x, y in pairs)
    denom = n * sxx - sx * sx
    b1 = (n * sxy - sx * sy) / denom if abs(denom) > 1e-12 else 0.0
    b0 = (sy - b1 * sx) / n
    mse_lin = sum((y - (b0 + b1 * x)) ** 2 for x, y in pairs) / n

    # Quadratic fit via 3x3 normal equations
    from labs.psychohistory.predictor import _solve_linear_system

    mat = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for x, y in pairs:
        phi = (1.0, x, x * x)
        for i in range(3):
            rhs[i] += phi[i] * y
            for j in range(3):
                mat[i][j] += phi[i] * phi[j]
    for i in range(3):
        mat[i][i] += 1e-9
    c = _solve_linear_system(mat, rhs)
    mse_quad = sum((y - (c[0] + c[1] * x + c[2] * x * x)) ** 2 for x, y in pairs) / n
    return mse_lin / var_y, mse_quad / var_y


def _jump_kurtosis_ratio(xs: Sequence[float]) -> float:
    # Skip initial equilibration transient so burn-in is not misclassified as exogenous shocks
    tail = xs[max(4, len(xs) // 8) :] if len(xs) >= 16 else xs
    if len(tail) < 8:
        return 1.0
    jumps = sorted(abs(tail[i] - tail[i - 1]) for i in range(1, len(tail)))
    med = jumps[len(jumps) // 2]
    # Use 2nd-largest jump to ensure repeated non-transient shocks, not single outlier
    hi_j = jumps[-2] if len(jumps) >= 4 else jumps[-1]
    return hi_j / max(med, 1e-6)


def _bimodality_score(xs: Sequence[float]) -> float:
    if len(xs) < 8:
        return 0.0
    mu = sum(xs) / len(xs)
    centered = [x - mu for x in xs]
    m2 = sum(c * c for c in centered) / len(xs)
    if m2 < 1e-10:
        return 0.0
    m3 = sum(c**3 for c in centered) / len(xs)
    m4 = sum(c**4 for c in centered) / len(xs)
    skew = m3 / (m2 ** 1.5)
    kurt = m4 / (m2 * m2)
    # Sarle's bimodality coefficient (> 0.555 indicates bimodal/uniform vs unimodal)
    return (skew * skew + 1.0) / max(kurt, 1e-6)


def classify_and_route_unknown_series(
    series: Sequence[float],
    *,
    series_name: str = "unknown_series",
    ir_module: Any = None,
    fn_name: str | None = None,
) -> UnknownDynamicsAssessment:
    """Blindly characterize dynamical regime and select one of 5 epistemic strategies."""
    xs = [float(v) for v in series]
    n = len(xs)

    # Gate 1: ONLY formal IR proof earns EXACT_FAST_FORWARD
    ir_status = "NOT_APPLICABLE"
    if ir_module is not None and fn_name is not None:
        from bootstrap.s3.predictive_discovery import DiscoveryStatus, discover_ir_patterns
        from bootstrap.s3.predictive_recognizer import analyze_ir_function
        from bootstrap.s3.predictive_scev import analyze_scev_function

        fn_obj = next((f for f in ir_module.functions if f.name == fn_name), None)
        if fn_obj is not None:
            recs = analyze_ir_function(fn_obj)
            scev_rep = analyze_scev_function(fn_obj)
            if any(r.recognized for r in recs) or any(lp.eligible for lp in scev_rep.loops):
                return UnknownDynamicsAssessment(
                    series_name=series_name,
                    length=n,
                    decision=StrategyDecision.EXACT_FAST_FORWARD,
                    detected_regime="formal_linear_or_crchain_ir",
                    ir_proof_status="RECOGNIZED_IR_PROOF_ELIGIBLE",
                    empirical_diagnostics={"length": float(n)},
                    rationale="Static IR recognizer/SCEV verified formal affine/polynomial recurrence structure.",
                )
            drep = discover_ir_patterns(ir_module, fn_name, run_empirical_probes=False)
            if any(p.verification_status == DiscoveryStatus.PROVED_EXACT for p in drep.patterns):
                return UnknownDynamicsAssessment(
                    series_name=series_name,
                    length=n,
                    decision=StrategyDecision.EXACT_FAST_FORWARD,
                    detected_regime="deductively_proved_ir_pattern",
                    ir_proof_status=DiscoveryStatus.PROVED_EXACT,
                    empirical_diagnostics={"length": float(n)},
                    rationale="Deductive Stage-2 IR verifier proved exact closed form.",
                )
            ir_status = "REJECTED_UNVERIFIED"

    # Gate 2: Insufficient evidence
    if n < 16 or any(math.isnan(v) or math.isinf(v) for v in xs):
        return UnknownDynamicsAssessment(
            series_name=series_name,
            length=n,
            decision=StrategyDecision.INSUFFICIENT_EVIDENCE,
            detected_regime="insufficient_sample_length_or_nonfinite",
            ir_proof_status=ir_status,
            empirical_diagnostics={"length": float(n)},
            rationale="Series has fewer than 16 samples or non-finite values; refusing confident extrapolation.",
        )

    lag1 = _lag1_autocorr(xs)
    lin_nmse, quad_nmse = _fit_quadratic_vs_linear_r2(xs)
    jump_ratio = _jump_kurtosis_ratio(xs)
    sarle_b = _bimodality_score(xs)

    # Periodic tail check on quantized series
    rounded = [round(v, 5) for v in xs]
    detected_period: int | None = None
    for per in range(1, min(20, n // 3 + 1)):
        if rounded[-per:] == rounded[-2 * per : -per] and rounded[-2 * per : -per] == rounded[-3 * per : -2 * per]:
            detected_period = per
            break

    # Out-of-sample forecastability check (strictly chronological)
    cmp1 = evaluate_forecasters(xs, series_name=series_name, horizon=1)
    best_e1 = min(cmp1.evaluations, key=lambda e: e.rmse)
    naive_e1 = next(e for e in cmp1.evaluations if e.model_name == "naive_persistence")
    mean_e1 = next(e for e in cmp1.evaluations if e.model_name == "historical_mean")

    diffs = [xs[i] - xs[i - 1] for i in range(1, n)]
    std_diff = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
    diag = {
        "lag1_autocorr": lag1,
        "lin_nmse": lin_nmse,
        "quad_nmse": quad_nmse,
        "jump_kurtosis_ratio": jump_ratio,
        "bimodality_coeff": sarle_b,
        "oos_best_rmse_h1": best_e1.rmse,
        "oos_naive_rmse_h1": naive_e1.rmse,
        "oos_mean_rmse_h1": mean_e1.rmse,
        "std_diff": std_diff,
    }
    if detected_period is not None:
        diag["detected_period"] = float(detected_period)

    # Nonlinear chaotic map detection: quadratic 1-step map sharply dominates linear AR & high volatility
    if lin_nmse > 0.45 and quad_nmse < 0.08 * max(lin_nmse, 1e-6):
        return UnknownDynamicsAssessment(
            series_name=series_name,
            length=n,
            decision=StrategyDecision.CONVENTIONAL_SIMULATION,
            detected_regime="nonlinear_chaotic_low_dim_map",
            ir_proof_status=ir_status,
            empirical_diagnostics=diag,
            rationale="Deterministic nonlinear map structure (quad NMSE << linear NMSE); multi-step chaos defeats linear statistical closure.",
        )

    # Regime shifts / heavy exogenous shocks / critical multimodal drift
    if jump_ratio >= 5.0 or (sarle_b >= 0.62 and lag1 > 0.65 and best_e1.rmse > 0.15):
        return UnknownDynamicsAssessment(
            series_name=series_name,
            length=n,
            decision=StrategyDecision.MONTE_CARLO_SIMULATION,
            detected_regime="regime_switching_or_critical_shock_process",
            ir_proof_status=ir_status,
            empirical_diagnostics=diag,
            rationale="Heavy shock tail ratio or persistent multimodal switching detected; Monte Carlo quantile ensembles required over point estimates.",
        )

    # Exact deterministic periodic modular sequence (observed empirically, still NOT IR-proved)
    if detected_period is not None:
        return UnknownDynamicsAssessment(
            series_name=series_name,
            length=n,
            decision=StrategyDecision.STATISTICAL_FORECAST,
            detected_regime=f"periodic_deterministic_period_{detected_period}",
            ir_proof_status=ir_status,
            empirical_diagnostics=diag,
            rationale=f"Empirical period-{detected_period} recurrence detected (without IR formal proof, routed conservatively to statistical/empirical forecast rather than EXACT_FAST_FORWARD).",
        )

    # Unpredictable high-innovation pure random walk or noisy series
    if best_e1.rmse > 1.05 * min(naive_e1.rmse, mean_e1.rmse) and lin_nmse > 0.85:
        return UnknownDynamicsAssessment(
            series_name=series_name,
            length=n,
            decision=StrategyDecision.MONTE_CARLO_SIMULATION,
            detected_regime="diffusive_or_high_uncertainty_process",
            ir_proof_status=ir_status,
            empirical_diagnostics=diag,
            rationale="OOS point forecaster does not dominate random-walk/mean baselines reliably; ensemble uncertainty bounds preferred.",
        )

    return UnknownDynamicsAssessment(
        series_name=series_name,
        length=n,
        decision=StrategyDecision.STATISTICAL_FORECAST,
        detected_regime="stationary_or_smooth_collective_macro",
        ir_proof_status=ir_status,
        empirical_diagnostics=diag,
        rationale=f"Smooth/mean-reverting macro dynamics cleanly forecast out-of-sample by {best_e1.model_name}.",
    )


def _fit_scaling_alpha(ns: Sequence[int], stds: Sequence[float]) -> float:
    """Fit fluctuation scaling std(M_N) ~ c * N^(-alpha); return alpha."""
    xs = [math.log(float(n)) for n in ns]
    ys = [math.log(max(s, 1e-12)) for s in stds]
    mux = sum(xs) / len(xs)
    muy = sum(ys) / len(ys)
    num = sum((x - mux) * (y - muy) for x, y in zip(xs, ys))
    den = sum((x - mux) ** 2 for x in xs)
    slope = num / den if den > 1e-12 else 0.0
    return -slope


def _ensemble_macro_fluctuation(
    config: CollectiveSimConfig,
    seeds: tuple[int, ...],
    artifacts: BackendArtifacts | None,
) -> dict[str, float]:
    trajs = run_ensemble_simulations(config, seeds=seeds, artifacts=artifacts)
    tail_stds = [t.steady_std_magnetization for t in trajs]
    final_abs = [abs(t.magnetization[-1]) for t in trajs]
    between_seed_vals = [sum(t.magnetization[-15:]) / 15.0 for t in trajs]
    mu_b = sum(between_seed_vals) / len(between_seed_vals)
    between_std = math.sqrt(sum((v - mu_b) ** 2 for v in between_seed_vals) / max(1, len(between_seed_vals) - 1))
    return {
        "mean_within_std": sum(tail_stds) / len(tail_stds),
        "between_seed_std": between_std,
        "mean_abs_final_mag": sum(final_abs) / len(final_abs),
    }


def evaluate_hypotheses_h1_to_h6(
    *,
    artifacts: BackendArtifacts | None = None,
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55, 66),
    scale_ns: tuple[int, ...] = (100, 1_000, 10_000),
) -> tuple[HypothesisResult, ...]:
    """Run controlled multi-seed statistical experiments evaluating falsifiable Hypotheses H1-H6."""
    results: list[HypothesisResult] = []

    # H1: Independent agents obey N^(-1/2) concentration
    ind_stds: list[float] = []
    for n in scale_ns:
        m = _ensemble_macro_fluctuation(
            CollectiveSimConfig(model="independent", n_agents=n, steps=60, p_up=0.58, turnover=0.95, backend="s3_native"),
            seeds,
            artifacts,
        )
        ind_stds.append(m["mean_within_std"])
    alpha_h1 = _fit_scaling_alpha(scale_ns, ind_stds)
    results.append(
        HypothesisResult(
            hypothesis_id="H1_LLN_INDEPENDENT_SCALING",
            statement="Independent binary agent ensembles concentrate with std(M_N) ~ N^(-alpha), alpha ~= 0.50.",
            null_hypothesis="alpha = 0 (fluctuations do not decay with N).",
            falsification_criterion="Reject if alpha < 0.35 or alpha > 0.65.",
            observed_metrics={"ns": list(scale_ns), "mean_within_stds": ind_stds, "alpha": alpha_h1},
            status="CONFIRMED" if 0.35 <= alpha_h1 <= 0.65 else "FALSIFIED",
        )
    )

    # H2: Weak coupling (J=0.4) preserves predictive gain over naive persistence and N scaling
    weak_stds: list[float] = []
    for n in scale_ns:
        m = _ensemble_macro_fluctuation(
            CollectiveSimConfig(model="curie_weiss", n_agents=n, steps=70, coupling_j=0.40, ext_field=0.10, turnover=0.70, backend="s3_native"),
            seeds,
            artifacts,
        )
        weak_stds.append(m["mean_within_std"])
    alpha_h2 = _fit_scaling_alpha(scale_ns, weak_stds)
    weak_traj = run_collective_simulation(
        CollectiveSimConfig(model="curie_weiss", n_agents=10_000, steps=140, coupling_j=0.40, ext_field=0.10, initial_bias=0.25, turnover=0.60, seed=101, backend="s3_native"),
        artifacts=artifacts,
    )
    weak_eval = evaluate_forecasters(weak_traj.magnetization, series_name="curie_weiss_j0.4", horizon=1, coupling_j=0.40, ext_field=0.10)
    ar_rmse = next(e.rmse for e in weak_eval.evaluations if e.model_name == "ar_3")
    kal_rmse = next(e.rmse for e in weak_eval.evaluations if e.model_name == "kalman_state_space")
    mf_rmse = next(e.rmse for e in weak_eval.evaluations if e.model_name == "mean_field_closure")
    naive_rmse = next(e.rmse for e in weak_eval.evaluations if e.model_name == "naive_persistence")
    best_stat_rmse = min(ar_rmse, kal_rmse, mf_rmse)
    results.append(
        HypothesisResult(
            hypothesis_id="H2_SUBCRITICAL_MACRO_PREDICTABILITY",
            statement="Weak subcritical coupling (J=0.4) retains concentration (alpha > 0.35) and enables Kalman/AR/mean-field improvement over naive persistence.",
            null_hypothesis="Statistical forecast RMSE >= naive persistence or alpha < 0.35.",
            falsification_criterion="Reject if min(kalman, ar_3, mean_field) >= naive_rmse or alpha < 0.35.",
            observed_metrics={
                "weak_stds": weak_stds,
                "alpha": alpha_h2,
                "kalman_rmse": kal_rmse,
                "ar_rmse": ar_rmse,
                "mean_field_rmse": mf_rmse,
                "naive_rmse": naive_rmse,
                "best_rmse_model": weak_eval.best_model_by_rmse,
            },
            status="CONFIRMED" if (alpha_h2 >= 0.35 and best_stat_rmse < naive_rmse) else "FALSIFIED",
        )
    )

    # H3 (Negative Control): Criticality J=1.0 amplifies fluctuations cleanly relative to subcritical J=0.4
    crit_stds: list[float] = []
    for n in scale_ns:
        m = _ensemble_macro_fluctuation(
            CollectiveSimConfig(model="curie_weiss", n_agents=n, steps=100, coupling_j=1.0, ext_field=0.0, turnover=0.70, backend="s3_native"),
            seeds,
            artifacts,
        )
        crit_stds.append(m["mean_within_std"] + m["between_seed_std"])
    alpha_h3 = _fit_scaling_alpha(scale_ns, crit_stds)
    amp_ratio = crit_stds[-1] / max(weak_stds[-1], 1e-9)
    results.append(
        HypothesisResult(
            hypothesis_id="H3_CRITICAL_AMPLIFICATION_NC",
            statement="At Curie-Weiss criticality J=1.0, collective fluctuations amplify (>2.5x subcritical J=0.4 at N=10k) and CLT scaling degrades.",
            null_hypothesis="Critical fluctuation <= 2.5x subcritical or alpha >= 0.45.",
            falsification_criterion="Reject if amplification_ratio < 2.5.",
            observed_metrics={
                "crit_total_stds": crit_stds,
                "weak_stds": weak_stds,
                "alpha_critical": alpha_h3,
                "amplification_ratio_at_max_n": amp_ratio,
            },
            status="CONFIRMED" if amp_ratio >= 2.5 else "FALSIFIED",
        )
    )

    # H4 (Negative Control): Synchronous external shocks saturate std(M_N) so alpha -> 0
    shock_stds: list[float] = []
    for n in scale_ns:
        m = _ensemble_macro_fluctuation(
            CollectiveSimConfig(
                model="regime_shock",
                n_agents=n,
                steps=90,
                coupling_j=0.50,
                ext_field=0.05,
                shock_prob=0.10,
                shock_amp=0.80,
                p_calm_to_stress=0.06,
                p_stress_to_calm=0.12,
                backend="s3_native",
            ),
            seeds,
            artifacts,
        )
        shock_stds.append(m["mean_within_std"])
    alpha_h4 = _fit_scaling_alpha(scale_ns, shock_stds)
    results.append(
        HypothesisResult(
            hypothesis_id="H4_SHOCK_REGIME_LLN_BREAKDOWN_NC",
            statement="Exogenous macro shocks & Markov regime shifts correlate all N agents synchronously, halting N^(-1/2) variance decay (alpha < 0.20).",
            null_hypothesis="Fluctuations keep decaying at CLT rate alpha >= 0.25.",
            falsification_criterion="Reject if alpha_shock >= 0.20.",
            observed_metrics={"shock_stds": shock_stds, "alpha_shock": alpha_h4},
            status="CONFIRMED" if alpha_h4 < 0.20 else "FALSIFIED",
        )
    )

    # H5 (Negative Control): Chaotic logistic map r=3.9 defeats multi-step statistical linear prediction
    x = 0.217
    chaos_seq: list[float] = []
    for _ in range(100):
        x = 3.9 * x * (1.0 - x)
        chaos_seq.append(x)
    chaos_assess = classify_and_route_unknown_series(chaos_seq, series_name="logistic_r3.9")
    chaos_h1 = evaluate_forecasters(chaos_seq, series_name="logistic_r3.9", horizon=1)
    chaos_h5 = evaluate_forecasters(chaos_seq, series_name="logistic_r3.9", horizon=5)
    ar_h1 = next(e.rmse for e in chaos_h1.evaluations if e.model_name == "ar_3")
    ar_h5 = next(e.rmse for e in chaos_h5.evaluations if e.model_name == "ar_3")
    results.append(
        HypothesisResult(
            hypothesis_id="H5_CHAOS_HORIZON_COLLAPSE_NC",
            statement="Chaotic deterministic dynamics (logistic r=3.9) defeats linear statistical prediction and is routed to CONVENTIONAL_SIMULATION.",
            null_hypothesis="AR(3) keeps low error across h=1 and h=5 or engine recommends EXACT/STATISTICAL_FORECAST.",
            falsification_criterion="Reject if strategy != CONVENTIONAL_SIMULATION or ar_h1 < 0.10.",
            observed_metrics={
                "strategy_decision": chaos_assess.decision,
                "ar_rmse_h1": ar_h1,
                "ar_rmse_h5": ar_h5,
                "quad_nmse": chaos_assess.empirical_diagnostics.get("quad_nmse"),
                "lin_nmse": chaos_assess.empirical_diagnostics.get("lin_nmse"),
            },
            status="CONFIRMED" if (chaos_assess.decision == StrategyDecision.CONVENTIONAL_SIMULATION and ar_h1 > 0.10) else "FALSIFIED",
        )
    )

    # H6: Network topology sensitivity at J=1.35: complete graph orders strongly vs 1D ring_k4 short-range suppression
    n_topo = 2_000
    mf_ord = _ensemble_macro_fluctuation(
        CollectiveSimConfig(model="curie_weiss", n_agents=n_topo, steps=80, coupling_j=1.35, ext_field=0.0, initial_bias=0.30, turnover=0.70, backend="s3_native"),
        seeds,
        artifacts,
    )
    ring_ord = _ensemble_macro_fluctuation(
        CollectiveSimConfig(model="ring_k4", n_agents=n_topo, steps=80, coupling_j=1.35, ext_field=0.0, initial_bias=0.30, turnover=0.70, backend="s3_native"),
        seeds,
        artifacts,
    )
    er_ord = _ensemble_macro_fluctuation(
        CollectiveSimConfig(model="erdos_renyi", n_agents=n_topo, steps=80, coupling_j=1.35, ext_field=0.0, initial_bias=0.30, turnover=0.70, backend="python"),
        seeds[:4],
        artifacts,
    )
    results.append(
        HypothesisResult(
            hypothesis_id="H6_TOPOLOGY_ORDERING_SENSITIVITY",
            statement="At supercritical J=1.35, global mean-field and sparse random graph topologies sustain higher spontaneous magnetization than short-range 1D ring_k4.",
            null_hypothesis="Mean |M_final| on complete/ER-4 <= mean |M_final| on 1D ring_k4.",
            falsification_criterion="Reject if mean_field |M| <= ring_k4 |M| + 0.05.",
            observed_metrics={
                "mean_field_abs_m": mf_ord["mean_abs_final_mag"],
                "erdos_renyi_abs_m": er_ord["mean_abs_final_mag"],
                "ring_k4_abs_m": ring_ord["mean_abs_final_mag"],
            },
            status="CONFIRMED" if mf_ord["mean_abs_final_mag"] > ring_ord["mean_abs_final_mag"] + 0.05 else "FALSIFIED",
        )
    )

    return tuple(results)
