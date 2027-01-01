"""S3 V8 Unknown Numerical Dynamics V4 — Blind Sequence & Abstention Suite.

Tests `discover_sequence_structure` across a strict 4-way split:
  - DESIGN
  - VALIDATION
  - HIDDEN_TEST
  - ADVERSARIAL_TEST
and verifies all 5 epistemic classes:
  - EXACT_PROVEN (only when backed by a deductively proved source IR pattern)
  - APPROXIMATE_FORECAST (observed sequence matches finite-difference / quasi-polynomial / linear recurrence / periodic / continuous relaxation with zero holdout error, without source proof)
  - INSUFFICIENT_EVIDENCE (short prefix)
  - UNIDENTIFIABLE (high-entropy / chaotic / noisy / PRNG / Collatz-like)
  - REJECTED (prefix spoof falsified on holdout or contradicting source pattern)
"""

from __future__ import annotations

import math

from bootstrap.s3.predictive_discovery import (
    DiscoveryStatus,
    SequenceConfidenceClass,
    discover_ir_patterns,
    discover_sequence_structure,
)


def _get_proved_quasi_m7_pattern():
    src = """
export fn quasi_m7(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 7)
        i = i + 1
    return acc
fn main() -> i64:
    return quasi_m7(10)
"""
    rep = discover_ir_patterns(
        src,
        "quasi_m7",
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
        allow_arbitrary_quasi_polynomials=True,
    )
    assert rep.patterns[0].verification_status == DiscoveryStatus.PROVED_EXACT
    return rep.patterns[0]


def test_v8_unknown_dynamics_v4_blind_splits_and_abstention():
    pat_m7 = _get_proved_quasi_m7_pattern()

    # 1. DESIGN SPLIT
    r_poly = discover_sequence_structure(
        [2 * k**3 - 5 * k + 11 for k in range(20)], sequence_name="design_cubic"
    )
    assert r_poly.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_poly.discovered_family == "POLYNOMIAL_FINITE_DIFFERENCE"
    assert r_poly.validation_max_abs_err == 0.0

    r_qm7_proved = discover_sequence_structure(
        [(k * k) // 7 for k in range(56)],
        sequence_name="design_quasi_m7_proved",
        source_pattern=pat_m7,
    )
    assert r_qm7_proved.confidence_class == SequenceConfidenceClass.EXACT_PROVEN
    assert r_qm7_proved.discovered_family == "QUASI_POLYNOMIAL_MOD_7"

    # 2. VALIDATION SPLIT (V4 extended integer moduli mod 9, mod 12, mod 15)
    for mod in (9, 12, 15):
        seq = [(k * k + k) // mod for k in range(8 * mod)]
        rep = discover_sequence_structure(seq, sequence_name=f"val_quasi_m{mod}")
        assert rep.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
        assert rep.discovered_family == f"QUASI_POLYNOMIAL_MOD_{mod}"
        assert rep.validation_max_abs_err == 0.0
        assert [int(x) for x in rep.forecast_horizon] == [
            (k * k + k) // mod for k in range(8 * mod, 8 * mod + 4)
        ]

    # 3. HIDDEN_TEST SPLIT (blind recurrences, continuous dynamics, modular orbits)
    tribonacci_2 = [1, 2]
    for _ in range(18):
        tribonacci_2.append(3 * tribonacci_2[-1] - tribonacci_2[-2])
    r_rec = discover_sequence_structure(tribonacci_2, sequence_name="hidden_linear_rec")
    assert r_rec.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_rec.discovered_family == "LINEAR_RECURRENCE"

    r_cont = discover_sequence_structure(
        [2.5 - 6.0 * (0.72**k) for k in range(22)], sequence_name="hidden_continuous_relax"
    )
    assert r_cont.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_cont.discovered_family == "CONTINUOUS_GEOMETRIC_RELAXATION"

    r_osc = discover_sequence_structure(
        [(0.88**k) * math.cos(0.37 * k) for k in range(24)], sequence_name="hidden_damped_osc"
    )
    assert r_osc.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_osc.discovered_family == "CONTINUOUS_LINEAR_RECURRENCE_O2"

    r_orb = discover_sequence_structure(
        [[5, -1, 8, 2, -4, 7, 0][k % 7] for k in range(35)], sequence_name="hidden_orbit_7"
    )
    assert r_orb.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_orb.discovered_family == "PERIODIC_ORBIT"

    # 4. ADVERSARIAL_TEST SPLIT (must abstain / reject with zero false positives)
    # 4a. Insufficient sample length
    r_short = discover_sequence_structure([1, 4, 9, 16, 25], sequence_name="adv_short_5")
    assert r_short.confidence_class == SequenceConfidenceClass.INSUFFICIENT_EVIDENCE

    # 4b. Prefix spoof (matches k^2 for k < 15, then switches to cubic jump)
    r_spoof = discover_sequence_structure(
        [k * k + (0 if k < 15 else (k - 14) ** 3) for k in range(21)],
        sequence_name="adv_poly_spoof",
        source_pattern=pat_m7,
    )
    assert r_spoof.confidence_class == SequenceConfidenceClass.REJECTED

    # 4c. Continuous regime shift spoof
    r_gspoof = discover_sequence_structure(
        [1.0 + 5.0 * (0.65**k) for k in range(17)]
        + [1.0 + 5.0 * (0.65**16) * (0.97 ** (k - 16)) for k in range(17, 22)],
        sequence_name="adv_geom_spoof",
    )
    assert r_gspoof.confidence_class == SequenceConfidenceClass.REJECTED

    # 4d. Collatz-like hailstone trajectory (high entropy, unidentifiable)
    collatz = [27]
    for _ in range(31):
        x = collatz[-1]
        collatz.append(x // 2 if x % 2 == 0 else 3 * x + 1)
    r_collatz = discover_sequence_structure(collatz, sequence_name="adv_collatz_27")
    assert r_collatz.confidence_class == SequenceConfidenceClass.UNIDENTIFIABLE

    # 4e. Chaotic logistic map r=3.99
    x = 0.27182818
    logistic = []
    for _ in range(28):
        x = 3.99 * x * (1.0 - x)
        logistic.append(x)
    r_log = discover_sequence_structure(logistic, sequence_name="adv_logistic_chaos")
    assert r_log.confidence_class == SequenceConfidenceClass.UNIDENTIFIABLE
