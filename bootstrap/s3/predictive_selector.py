"""Explicit Cost-Model Strategy Selector for S3 Predictive Compute V2.

Balances T_total = T_disc + T_ver + T_accel against T_conv = steps * c_step,
distinguishing single-query vs warm-cache vs amortized multi-query regimes
and preventing net predictive slowdowns on short horizons or chaotic fallback maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .predictive_recognizer import ArithmeticDomain, PatternClass, RecognizerResult


class SelectorDecision:
    USE_CONVENTIONAL = "USE_CONVENTIONAL"
    TRY_BRENT = "TRY_BRENT"
    TRY_HASHLIFE = "TRY_HASHLIFE"
    TRY_LINEAR_OPERATOR = "TRY_LINEAR_OPERATOR"
    TRY_AFFINE_RECURRENCE = "TRY_AFFINE_RECURRENCE"
    TRY_GF2_FAST_FORWARD = "TRY_GF2_FAST_FORWARD"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    RESOURCE_BUDGET_EXCEEDED = "RESOURCE_BUDGET_EXCEEDED"


class SpeedupRegime:
    SINGLE_QUERY_SPEEDUP = "SINGLE_QUERY_SPEEDUP"
    WARM_CACHE_SPEEDUP = "WARM_CACHE_SPEEDUP"
    AMORTIZED_MULTI_QUERY_SPEEDUP = "AMORTIZED_MULTI_QUERY_SPEEDUP"
    CONVENTIONAL_FASTER_OR_FALLBACK = "CONVENTIONAL_FASTER_OR_FALLBACK"


@dataclass(frozen=True, slots=True)
class CostModelParams:
    """Empirical microsecond cost calibration for conservative break-even decisions (WSL2 x86_64)."""

    ir_step_us: float = 59.3
    ir_discovery_verify_us: float = 3450.0
    ir_matmul_per_bit_us: float = 1.6
    ir_native_step_ns: float = 4.8
    ir_native_fastpath_overhead_ns: float = 140.0
    c11_ca_step_per_cell_us: float = 0.0015
    c11_ca2d_step_per_cell_us: float = 0.016
    python_ca_step_overhead_us: float = 46.0
    gf2_discovery_verify_us: float = 230.0
    gf2_matpow_per_width_step_us: float = 0.06
    hashlife_cold_setup_us: float = 1250.0
    safety_margin_ratio: float = 0.75  # require T_pred < 0.75 * T_conv


@dataclass(frozen=True, slots=True)
class StrategySelection:
    """Explainable decision record from PredictiveStrategySelector."""

    decision: str
    speedup_regime: str
    rationale: str
    estimated_conventional_us: float
    estimated_predictive_us: float
    estimated_speedup: float
    discovery_step_budget: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "speedup_regime": self.speedup_regime,
            "rationale": self.rationale,
            "estimated_conventional_us": round(self.estimated_conventional_us, 3),
            "estimated_predictive_us": round(self.estimated_predictive_us, 3),
            "estimated_speedup": round(self.estimated_speedup, 3),
            "discovery_step_budget": self.discovery_step_budget,
            "metadata": self.metadata,
        }


def select_ir_strategy(
    rec: RecognizerResult,
    steps: int,
    *,
    expected_queries: int = 1,
    max_time_budget_us: float = 5_000_000.0,
    costs: CostModelParams | None = None,
) -> StrategySelection:
    """Choose optimal strategy for an S3 IR loop using T_total vs T_conv cost model."""
    c = costs or CostModelParams()
    if not rec.recognized:
        return StrategySelection(
            decision=SelectorDecision.USE_CONVENTIONAL,
            speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
            rationale=f"IR recognizer rejected optimization ({rec.rejection_reason})",
            estimated_conventional_us=max(steps, 1) * c.ir_step_us,
            estimated_predictive_us=max(steps, 1) * c.ir_step_us,
            estimated_speedup=1.0,
            discovery_step_budget=0,
            metadata={"rejection_reason": rec.rejection_reason},
        )

    dim = int(rec.cost_model_features.get("state_dimension", 1))
    log_t = max(steps.bit_length(), 1)
    t_conv = max(steps, 1) * c.ir_step_us * max(dim, 1)
    t_disc_ver = c.ir_discovery_verify_us / max(expected_queries, 1)
    t_accel = c.ir_matmul_per_bit_us * (dim ** 2) * log_t
    t_pred = t_disc_ver + t_accel

    if t_pred > max_time_budget_us:
        return StrategySelection(
            decision=SelectorDecision.RESOURCE_BUDGET_EXCEEDED,
            speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
            rationale="Estimated discovery/verification exceeds configured time budget",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=t_pred,
            estimated_speedup=t_conv / max(t_pred, 1e-6),
            discovery_step_budget=0,
        )

    if t_pred >= c.safety_margin_ratio * t_conv:
        return StrategySelection(
            decision=SelectorDecision.USE_CONVENTIONAL,
            speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
            rationale=f"Short horizon T={steps}: conventional cost ({t_conv:.1f}us) < break-even predictive cost ({t_pred:.1f}us)",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=t_pred,
            estimated_speedup=1.0,
            discovery_step_budget=0,
        )

    decision = (
        SelectorDecision.TRY_LINEAR_OPERATOR
        if rec.pattern_class == PatternClass.COUPLED_LINEAR_SYSTEM
        else SelectorDecision.TRY_AFFINE_RECURRENCE
    )
    regime = (
        SpeedupRegime.AMORTIZED_MULTI_QUERY_SPEEDUP
        if expected_queries > 1
        else SpeedupRegime.SINGLE_QUERY_SPEEDUP
    )
    return StrategySelection(
        decision=decision,
        speedup_regime=regime,
        rationale=f"Certified {rec.pattern_class} achieves predicted {t_conv / t_pred:.1f}x speedup at T={steps}",
        estimated_conventional_us=t_conv,
        estimated_predictive_us=t_pred,
        estimated_speedup=t_conv / t_pred,
        discovery_step_budget=0,
        metadata={"dimension": dim, "expected_queries": expected_queries},
    )


def select_ca_strategy(
    ca_name: str,
    width: int,
    height: int,
    steps: int,
    *,
    boundary: str = "fixed_zero",
    lightcone_safe: bool = False,
    warm_cache: bool = False,
    expected_queries: int = 1,
    native_available: bool = True,
    discovery_step_budget: int = 20_000,
    initial_density: float | None = None,
    costs: CostModelParams | None = None,
) -> StrategySelection:
    """Choose between conventional C11/S3, GF(2), Hashlife V1/V2, or Brent cycle jumping."""
    c = costs or CostModelParams()
    cells = max(width * height, 1)
    cell_us = c.c11_ca2d_step_per_cell_us if ca_name in {"conway", "highlife"} else c.c11_ca_step_per_cell_us
    if native_available:
        t_conv = max(steps, 1) * cells * cell_us + c.python_ca_step_overhead_us
    else:
        t_conv = max(steps, 1) * (cells * cell_us * 50.0 + c.python_ca_step_overhead_us)
    step_us = t_conv / max(steps, 1)

    # 1. Exact GF(2) Linear 1D Cellular Automata (Rule 90, Rule 150)
    if ca_name in {"rule60", "rule90", "rule102", "rule150"}:
        log_t = max(steps.bit_length(), 1)
        t_disc = 0.0 if warm_cache else c.gf2_discovery_verify_us
        t_accel = (width * log_t * c.gf2_matpow_per_width_step_us) / (4.0 if warm_cache else 1.0)
        t_pred = t_disc / max(expected_queries, 1) + t_accel
        if t_pred < c.safety_margin_ratio * t_conv:
            regime = (
                SpeedupRegime.WARM_CACHE_SPEEDUP
                if warm_cache
                else (SpeedupRegime.AMORTIZED_MULTI_QUERY_SPEEDUP if expected_queries > 1 else SpeedupRegime.SINGLE_QUERY_SPEEDUP)
            )
            return StrategySelection(
                decision=SelectorDecision.TRY_GF2_FAST_FORWARD,
                speedup_regime=regime,
                rationale=f"GF(2) A^T x_0 applies to {ca_name} ({boundary}); predicted {t_conv / t_pred:.1f}x speedup",
                estimated_conventional_us=t_conv,
                estimated_predictive_us=t_pred,
                estimated_speedup=t_conv / t_pred,
                discovery_step_budget=0,
            )
        return StrategySelection(
            decision=SelectorDecision.USE_CONVENTIONAL,
            speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
            rationale=f"Small horizon T={steps}: conventional stepping faster than GF(2) matrix setup",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=t_pred,
            estimated_speedup=1.0,
            discovery_step_budget=0,
        )

    # 2. Known chaotic/Turing-complete 1D automata: Rule 30 -> Brent only if budget makes sense & T large
    if ca_name in {"rule30", "rule110"}:
        if steps <= 64:
            return StrategySelection(
                decision=SelectorDecision.USE_CONVENTIONAL,
                speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
                rationale=f"Short horizon T={steps} on {ca_name}: conventional stepping beats cycle search",
                estimated_conventional_us=t_conv,
                estimated_predictive_us=t_conv * 1.1,
                estimated_speedup=1.0,
                discovery_step_budget=0,
            )
        capped_budget = min(discovery_step_budget, max(steps // 2, 1))
        return StrategySelection(
            decision=SelectorDecision.TRY_BRENT,
            speedup_regime=SpeedupRegime.SINGLE_QUERY_SPEEDUP,
            rationale=f"No algebraic shortcut for {ca_name}; bounded Brent search (budget={capped_budget}) with conventional fallback",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=min(t_conv, capped_budget * step_us),
            estimated_speedup=t_conv / max(min(t_conv, capped_budget * step_us), 1e-6),
            discovery_step_budget=capped_budget,
        )

    # 3. 2D Conway / HighLife: Hashlife (V1 lightcone or V2 wall-aware) vs Brent vs Conventional
    if ca_name in {"conway", "highlife"}:
        if steps <= 24 and not warm_cache:
            return StrategySelection(
                decision=SelectorDecision.USE_CONVENTIONAL,
                speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
                rationale=f"Short horizon T={steps}: conventional native kernel avoids Hashlife/Brent setup overhead",
                estimated_conventional_us=t_conv,
                estimated_predictive_us=c.hashlife_cold_setup_us,
                estimated_speedup=1.0,
                discovery_step_budget=0,
            )
        # Dense chaotic cold grids on moderate horizons rarely compress in Hashlife: prefer conventional C11
        if initial_density is not None and initial_density >= 0.18 and not lightcone_safe and not warm_cache and steps <= 512:
            return StrategySelection(
                decision=SelectorDecision.USE_CONVENTIONAL,
                speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
                rationale=f"Dense cold 2D CA (fill={initial_density:.2f}) at T={steps}: conventional C11 avoids quadtree thrashing",
                estimated_conventional_us=t_conv,
                estimated_predictive_us=c.hashlife_cold_setup_us + 25.0 * max(steps.bit_length(), 1),
                estimated_speedup=1.0,
                discovery_step_budget=0,
                metadata={"initial_density": initial_density, "prefilter": "dense_2d_ca"},
            )
        # Prefer Hashlife when lightcone safe OR when warm/large grid + sufficiently long cold horizon
        if lightcone_safe or warm_cache or (cells >= 1024 and steps >= 256):
            regime = SpeedupRegime.WARM_CACHE_SPEEDUP if warm_cache else SpeedupRegime.SINGLE_QUERY_SPEEDUP
            t_hl = (80.0 if warm_cache else c.hashlife_cold_setup_us) + 25.0 * max(steps.bit_length(), 1)
            if t_hl < c.safety_margin_ratio * t_conv or (lightcone_safe and steps >= 128):
                return StrategySelection(
                    decision=SelectorDecision.TRY_HASHLIFE,
                    speedup_regime=regime,
                    rationale="Hashlife (" + ("V1 lightcone" if lightcone_safe else "V2 wall-aware") + ") cost-beneficial",
                    estimated_conventional_us=t_conv,
                    estimated_predictive_us=t_hl,
                    estimated_speedup=t_conv / max(t_hl, 1e-6),
                    discovery_step_budget=0,
                    metadata={"hashlife_mode": "v1_lightcone" if lightcone_safe else "v2_wall_aware"},
                )
        # Compact finite 2D grids often hit glider/blinker attractors fast via native Brent
        capped_budget = min(discovery_step_budget, max(steps // 2, 1))
        return StrategySelection(
            decision=SelectorDecision.TRY_BRENT,
            speedup_regime=SpeedupRegime.SINGLE_QUERY_SPEEDUP,
            rationale="Finite-grid attractor check via bounded Brent before full grid simulation",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=min(t_conv, capped_budget * step_us),
            estimated_speedup=t_conv / max(min(t_conv, capped_budget * step_us), 1e-6),
            discovery_step_budget=capped_budget,
        )

    # 4. General finite discrete CA (e.g. cyclic_ternary)
    if steps <= 32:
        return StrategySelection(
            decision=SelectorDecision.USE_CONVENTIONAL,
            speedup_regime=SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK,
            rationale="Short horizon conventional preference",
            estimated_conventional_us=t_conv,
            estimated_predictive_us=t_conv * 1.1,
            estimated_speedup=1.0,
            discovery_step_budget=0,
        )
    capped_budget = min(discovery_step_budget, max(steps // 2, 1))
    return StrategySelection(
        decision=SelectorDecision.TRY_BRENT,
        speedup_regime=SpeedupRegime.SINGLE_QUERY_SPEEDUP,
        rationale="General finite deterministic CA -> bounded Brent cycle search",
        estimated_conventional_us=t_conv,
        estimated_predictive_us=min(t_conv, capped_budget * step_us),
        estimated_speedup=t_conv / max(min(t_conv, capped_budget * step_us), 1e-6),
        discovery_step_budget=capped_budget,
    )


def select_native_small_t_cutoff(
    rec: RecognizerResult | None = None,
    costs: CostModelParams | None = None,
) -> int:
    """Compute calibrated small-T cutoff for native O(log T) compiled fast paths.

    Below this trip count, executing the original native loop directly beats
    O(log T) mulmod/matrix binary exponentiation setup overhead.
    """
    c = costs or CostModelParams()
    if rec is None:
        return 16
    dim = max(int(rec.cost_model_features.get("state_dimension", 1)), 1)
    has_mod = rec.modulus_expr is not None or bool(rec.cost_model_features.get("has_modulus", False))
    cost_factor = (float(dim) ** 1.5 if has_mod else float(dim) * 0.65)
    raw = (c.ir_native_fastpath_overhead_ns * cost_factor) / max(c.ir_native_step_ns * c.safety_margin_ratio, 1e-6)
    # Clamp to clean hardware-calibrated powers/multiples [16, 64]
    if has_mod and dim >= 2:
        return max(48, min(64, int(round(raw / 8.0) * 8)))
    if has_mod:
        return max(32, min(48, int(round(raw / 8.0) * 8)))
    return max(16, min(32, int(round(raw / 8.0) * 8)))


def select_native_discovery_cutoff(
    *,
    degree: int = 1,
    quasi_modulus: int = 1,
    costs: CostModelParams | None = None,
) -> int:
    """Compute break-even trip-count cutoff for discovered polynomial/quasi-polynomial paths.

    Balances closed-form binomial evaluation + modulus selection overhead against
    the native conventional loop cost (`c.ir_native_step_ns`).
    """
    c = costs or CostModelParams()
    deg = max(int(degree), 1)
    qmod = max(int(quasi_modulus), 1)
    extra_ns = 32.0 + 18.0 * float(deg) + (42.0 if qmod > 1 else 0.0) + 12.0 * max(qmod - 2, 0)
    raw = (c.ir_native_fastpath_overhead_ns + extra_ns) / max(c.ir_native_step_ns * c.safety_margin_ratio, 1e-6)
    base = max(16, min(48, int((raw + 3.0) // 4.0) * 4))
    if qmod <= 2 and deg <= 4:
        return 16
    return max(base, 2 * qmod, 16)


def estimate_discovery_amortization(
    *,
    discovery_verify_us: float,
    conv_call_us: float,
    pred_call_us: float,
) -> dict[str, Any]:
    """Summarize cold discovery+proof amortization vs net per-call savings."""
    gain_us = conv_call_us - pred_call_us
    if gain_us <= 0.0:
        return {
            "beneficial": False,
            "per_call_gain_us": round(gain_us, 6),
            "break_even_calls": None,
            "reason": "NEGATIVE_PER_CALL_GAIN_AT_GIVEN_HORIZON",
        }
    calls = int(discovery_verify_us // gain_us) + 1 if discovery_verify_us > 0.0 else 1
    return {
        "beneficial": True,
        "per_call_gain_us": round(gain_us, 6),
        "break_even_calls": calls,
        "reason": "AMORTIZES_ACROSS_CALLS",
    }


