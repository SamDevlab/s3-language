"""Correctness, mathematical guard, and negative-control tests for S3 Predictive Compute V1."""

from __future__ import annotations

from array import array

from labs.predictive.predictive_compute import (
    HashlifeEngine,
    PredictiveComputeToolkit,
    check_finite_boundary_lightcone_safety,
    discover_and_verify_integer_recurrence,
    run_certified_linear_recurrence,
    run_empirical_sequence_prediction,
    run_hashlife_finite_grid,
)
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit


def _run_conventional(toolkit, name: str, init: list[int], w: int, h: int, steps: int) -> array:
    prepared = toolkit.prepare(name, w, h, init)
    return prepared.run(steps)


def test_brent_cycle_jump_all_s3_cellular_automata_and_rule30_negative_control() -> None:
    toolkit = create_cellular_toolkit(backend="hosted")
    pred = PredictiveComputeToolkit(toolkit)

    # 1. Conway blinker (7x7, period 2)
    conway_init = [0] * 49
    conway_init[3 * 7 + 2] = 1
    conway_init[3 * 7 + 3] = 1
    conway_init[3 * 7 + 4] = 1
    res_conway = pred.run_steps("conway", conway_init, 7, 7, 251, strategy="brent")
    expected_conway = _run_conventional(toolkit, "conway", conway_init, 7, 7, 251)
    assert res_conway.accelerated is True
    assert res_conway.certificate.method_used == "cycle_jump_brent"
    assert res_conway.certificate.soundness_class == "MATHEMATICAL_PROOF_WITH_ASSUMPTIONS"
    assert res_conway.certificate.details["lambda"] == 2
    assert list(res_conway.final_state) == list(expected_conway)

    # 2. HighLife blinker (7x7, period 2)
    res_hl = pred.run_steps("highlife", conway_init, 7, 7, 250, strategy="brent")
    expected_hl = _run_conventional(toolkit, "highlife", conway_init, 7, 7, 250)
    assert res_hl.accelerated is True
    assert list(res_hl.final_state) == list(expected_hl)

    # 3. Rule 110 finite line (width=15, periodic attractor)
    r110_init = [0] * 15
    r110_init[7] = 1
    r110_init[8] = 1
    r110_init[10] = 1
    res_110 = pred.run_steps("rule110", r110_init, 15, 1, 300, strategy="brent")
    expected_110 = _run_conventional(toolkit, "rule110", r110_init, 15, 1, 300)
    assert res_110.accelerated is True
    assert list(res_110.final_state) == list(expected_110)

    # 4. Cyclic ternary (6x6 finite grid)
    cyc_init = [(r * 3 + c) % 3 for r in range(6) for c in range(6)]
    res_cyc = pred.run_steps("cyclic_ternary", cyc_init, 6, 6, 200, strategy="brent")
    expected_cyc = _run_conventional(toolkit, "cyclic_ternary", cyc_init, 6, 6, 200)
    assert res_cyc.accelerated is True
    assert list(res_cyc.final_state) == list(expected_cyc)

    # 5. Negative control: Rule 30 width=31 with small discovery budget -> fallback
    r30_init = [0] * 31
    r30_init[15] = 1
    res_r30 = pred.run_steps("rule30", r30_init, 31, 1, 120, strategy="brent", discovery_step_budget=40)
    expected_r30 = _run_conventional(toolkit, "rule30", r30_init, 31, 1, 120)
    assert res_r30.accelerated is False
    assert res_r30.fallback_reason == "NO_CYCLE_WITHIN_BUDGET"
    assert res_r30.certificate.method_used == "conventional_fallback"
    assert list(res_r30.final_state) == list(expected_r30)


def test_hashlife_finite_safety_parity_and_boundary_negative_control() -> None:
    toolkit = create_cellular_toolkit(backend="hosted")

    # Light-cone safe 40x40 centered glider for 8 steps
    w, h = 40, 40
    safe_grid = [0] * (w * h)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        safe_grid[(18 + dr) * w + (18 + dc)] = 1

    safe, _ = check_finite_boundary_lightcone_safety(safe_grid, w, h, 8)
    assert safe is True

    res_hl = run_hashlife_finite_grid(safe_grid, w, h, 8, rule="conway")
    expected = _run_conventional(toolkit, "conway", safe_grid, w, h, 8)
    assert res_hl.accelerated is True
    assert res_hl.certificate.method_used == "hashlife_quadtree"
    assert res_hl.certificate.soundness_class == "MATHEMATICAL_PROOF_WITH_ASSUMPTIONS"
    assert list(res_hl.final_state) == list(expected)

    # HighLife B36/S23 replicator/pattern parity
    hl_grid = [0] * (w * h)
    for dr, dc in ((0, 2), (0, 3), (0, 4), (1, 1), (1, 4), (2, 0), (2, 4), (3, 0), (4, 0), (4, 1), (4, 2)):
        hl_grid[(17 + dr) * w + (17 + dc)] = 1
    res_highlife = run_hashlife_finite_grid(hl_grid, w, h, 6, rule="highlife")
    expected_highlife = _run_conventional(toolkit, "highlife", hl_grid, w, h, 6)
    assert list(res_highlife.final_state) == list(expected_highlife)

    # Negative control: glider hits finite 10x10 wall within 20 steps -> must reject Hashlife
    small_w, small_h = 10, 10
    edge_grid = [0] * (small_w * small_h)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        edge_grid[(5 + dr) * small_w + (5 + dc)] = 1

    toolkit.release("conway")
    prepared_small = toolkit.prepare("conway", small_w, small_h, edge_grid)

    def _conv_step(buf: array) -> array:
        prepared_small.reset(buf)
        prepared_small.step()
        return prepared_small.snapshot()

    res_unsafe = run_hashlife_finite_grid(
        edge_grid, small_w, small_h, 20, rule="conway", fallback_step_fn=_conv_step
    )
    toolkit.release("conway")
    expected_small = _run_conventional(toolkit, "conway", edge_grid, small_w, small_h, 20)
    assert res_unsafe.accelerated is False
    assert res_unsafe.fallback_reason == "BOUNDARY_LIGHTCONE_UNSAFE"
    assert res_unsafe.certificate.method_used == "conventional_fallback"
    assert list(res_unsafe.final_state) == list(expected_small)


def test_hashlife_unbounded_glider_long_horizon() -> None:
    engine = HashlifeEngine(rule="conway")
    glider = {(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)}
    # A Conway glider translates by (+1, +1) every 4 generations.
    out_64 = engine.advance_unbounded(glider, 64)
    assert out_64 == {(r + 16, c + 16) for r, c in glider}
    out_256 = engine.advance_unbounded(glider, 256)
    assert out_256 == {(r + 64, c + 64) for r, c in glider}
    assert engine.cache_hits > 0


def test_linear_affine_recurrences_and_anti_false_positive_controls() -> None:
    # 1. Certified Fibonacci at T=200
    a, b = 0, 1
    for _ in range(200):
        a, b = b, a + b
    fib_res = run_certified_linear_recurrence([1, 1], [0, 1], 200)
    assert fib_res.accelerated is True
    assert fib_res.certificate.soundness_class == "MATHEMATICAL_PROOF_WITH_ASSUMPTIONS"
    assert fib_res.final_state == a

    # 2. Certified affine recurrence: x[n] = 3*x[n-1] + 7, x[0] = 2
    x = 2
    for _ in range(50):
        x = 3 * x + 7
    aff_res = run_certified_linear_recurrence([3], [2], 50, constant_term=7)
    assert aff_res.final_state == x

    # 3. Empirical Hankel discovery on Tribonacci with held-out tail verification
    trib = [0, 0, 1]
    for _ in range(120):
        trib.append(trib[-1] + trib[-2] + trib[-3])
    emp_res = run_empirical_sequence_prediction(
        lambda: trib[:16], prefix_len=16, target_index=100, max_order=6, min_verify_tail=4
    )
    assert emp_res.accelerated is True
    assert emp_res.certificate.soundness_class == "EMPIRICALLY_SUPPORTED"
    assert emp_res.certificate.details["coeffs"] == [1, 1, 1]
    assert emp_res.final_state == trib[100]

    # 4. Negative control: piecewise-perturbed sequence that matches Fibonacci for 6 terms, then diverges
    poisoned = [0, 1, 1, 2, 3, 5, 8, 999, 1007, 2006]
    coeffs, reason = discover_and_verify_integer_recurrence(poisoned, max_order=2, min_verify_tail=4)
    assert coeffs is None
    assert reason == "NO_VERIFIED_INTEGER_RECURRENCE"

    # 5. Negative control: nonlinear quadratic mod 97 falls back cleanly
    nl = [3]
    for _ in range(60):
        nl.append((nl[-1] * nl[-1] + 1) % 97)
    nl_res = run_empirical_sequence_prediction(
        lambda: nl[:14],
        prefix_len=14,
        target_index=50,
        max_order=4,
        min_verify_tail=4,
        conventional_eval=lambda idx: nl[idx],
    )
    assert nl_res.accelerated is False
    assert nl_res.fallback_reason == "NO_VERIFIED_INTEGER_RECURRENCE"
    assert nl_res.final_state == nl[50]


def test_predictive_compute_native_backend_and_workbench_cli() -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    toolkit = create_cellular_toolkit(backend="native")
    try:
        pred = PredictiveComputeToolkit(toolkit)
        init = [0] * 49
        init[3 * 7 + 2] = 1
        init[3 * 7 + 3] = 1
        init[3 * 7 + 4] = 1
        res = pred.run_steps("conway", init, 7, 7, 401, strategy="brent")
        expected = _run_conventional(toolkit, "conway", init, 7, 7, 401)
        assert res.accelerated is True
        assert list(res.final_state) == list(expected)
    finally:
        toolkit.close()

    workbench = Path(__file__).resolve().parents[1] / "tools" / "s3_science.py"
    out = subprocess.check_output(
        [sys.executable, str(workbench), "predictive", "--ca", "conway", "--width", "9", "--height", "9", "--steps", "200", "--strategy", "brent"],
        text=True,
    )
    payload = json.loads(out)
    assert payload["experimental"] is True
    assert payload["accelerated"] is True
    assert payload["method_used"] == "cycle_jump_brent"
    assert payload["details"]["lambda"] == 2
