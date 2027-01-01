"""Tests for S3 V7 Unknown Numerical Dynamics V3 (continuous relaxation, damped oscillation,
extended mod-k cosets, and zero-false-positive chaotic/noisy/spoof abstention).
"""

from __future__ import annotations

import math

from bootstrap.s3.predictive_discovery import (
    DiscoveryPatternClass,
    DiscoveryStatus,
    SequenceConfidenceClass,
    discover_ir_patterns,
    discover_sequence_structure,
)


def test_unknown_dynamics_v3_continuous_and_extended_mod_k() -> None:
    # 1. Extended coset moduli m in {6, 10, 12} with minimal period m (k^2 has full mod-m residue)
    seq_m6 = [(k * k) // 6 for k in range(48)]
    r_m6 = discover_sequence_structure(seq_m6, sequence_name="quasi_m6", horizon=4)
    assert r_m6.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_m6.discovered_family == "QUASI_POLYNOMIAL_MOD_6"
    assert not r_m6.source_aware_verified
    assert r_m6.validation_max_abs_err == 0.0
    assert r_m6.forecast_horizon == tuple(float((k * k) // 6) for k in range(48, 52))

    seq_m10 = [(k * k) // 10 for k in range(80)]
    r_m10 = discover_sequence_structure(seq_m10, sequence_name="quasi_m10", horizon=3)
    assert r_m10.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_m10.discovered_family == "QUASI_POLYNOMIAL_MOD_10"
    assert r_m10.forecast_horizon == tuple(float((k * k) // 10) for k in range(80, 83))

    # 2. Continuous affine geometric relaxation: x_k = x_inf + A * rho^k
    seq_geom = [1.25 + 8.5 * (0.68**k) for k in range(20)]
    r_geom = discover_sequence_structure(seq_geom, sequence_name="poisson_relax", horizon=4)
    assert r_geom.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_geom.discovered_family == "CONTINUOUS_GEOMETRIC_RELAXATION"
    assert not r_geom.source_aware_verified
    assert r_geom.validation_max_abs_err < 1e-10
    for j, pred in enumerate(r_geom.forecast_horizon):
        expected = 1.25 + 8.5 * (0.68 ** (20 + j))
        assert abs(pred - expected) < 1e-10

    # 3. Continuous damped harmonic oscillator: x_k = 0.85^k * cos(0.45 * k)
    seq_osc = [(0.85**k) * math.cos(0.45 * k) for k in range(24)]
    r_osc = discover_sequence_structure(seq_osc, sequence_name="damped_cos", horizon=4)
    assert r_osc.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_osc.discovered_family == "CONTINUOUS_LINEAR_RECURRENCE_O2"
    assert r_osc.validation_max_abs_err < 1e-10
    for j, pred in enumerate(r_osc.forecast_horizon):
        expected = (0.85 ** (24 + j)) * math.cos(0.45 * (24 + j))
        assert abs(pred - expected) < 1e-9


def test_unknown_dynamics_v3_abstains_on_noise_chaos_and_regime_spoofs() -> None:
    # 1. Regime-switch spoof on geometric decay (matches training prefix k < 16, diverges on validation tail)
    seq_spoof_geom = [1.25 + 8.5 * (0.68**k) for k in range(17)] + [
        1.25 + 8.5 * (0.68**16) * (0.95 ** (k - 16)) for k in range(17, 22)
    ]
    r_spoof_geom = discover_sequence_structure(seq_spoof_geom, sequence_name="geom_spoof")
    assert r_spoof_geom.confidence_class == SequenceConfidenceClass.REJECTED
    assert r_spoof_geom.rejection_reason == "FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF"

    # 2. Chaotic logistic map r = 3.99 -> UNIDENTIFIABLE
    x = 0.314159265
    logistic = []
    for _ in range(24):
        x = 3.99 * x * (1.0 - x)
        logistic.append(x)
    r_log = discover_sequence_structure(logistic, sequence_name="logistic_chaos")
    assert r_log.confidence_class == SequenceConfidenceClass.UNIDENTIFIABLE

    # 3. Noisy continuous decay -> UNIDENTIFIABLE (zero false-positive forecast)
    noisy_geom = [1.25 + 8.5 * (0.68**k) + 0.05 * math.sin(2.3 * k) for k in range(24)]
    r_noisy = discover_sequence_structure(noisy_geom, sequence_name="noisy_decay")
    assert r_noisy.confidence_class == SequenceConfidenceClass.UNIDENTIFIABLE

    # 4. Inhomogeneous integer recurrence s_k = 2*s_{k-1} + 3 -> order-2 homogeneous recurrence
    s = [1]
    for _ in range(15):
        s.append(2 * s[-1] + 3)
    r_inhom = discover_sequence_structure(s, sequence_name="affine_doubling", horizon=3)
    assert r_inhom.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_inhom.discovered_family == "LINEAR_RECURRENCE"
    assert r_inhom.validation_max_abs_err == 0.0

    # 5. Source IR proof guard: unsupported modulus /7 stays DISCOVERY_REJECTED_UNVERIFIED
    ir_rep = discover_ir_patterns(
        """
export fn div7(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 7)
        i = i + 1
    return acc
fn main() -> i64:
    return div7(10)
""",
        "div7",
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
    )
    assert ir_rep.patterns[0].verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
    assert ir_rep.patterns[0].pattern_class == DiscoveryPatternClass.REJECTED_NON_EXACT_DIVISION
