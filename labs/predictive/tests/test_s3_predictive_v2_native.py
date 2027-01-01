"""Wave 8 & Wave 9 tests: C11 Native Predictive Engine parity & Strategy Selector cost decisions."""

from __future__ import annotations

import random

from labs.predictive.predictive_compute import run_cycle_jump_brent
from labs.predictive.predictive_compute_v2 import predictive_analyze
from labs.predictive.predictive_gf2 import run_gf2_ca
from labs.predictive.predictive_native import get_native_predictive_library
from bootstrap.s3.predictive_selector import (
    SelectorDecision,
    SpeedupRegime,
    select_ca_strategy,
    select_ir_strategy,
)
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit


def test_c11_native_parity_against_python_and_s3_compute() -> None:
    lib = get_native_predictive_library()

    # 1. Conway 16x16 blinker + glider parity across C11 conventional, C11 Brent, and S3 Compute native
    w, h = 16, 16
    init = [0] * (w * h)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        init[(2 + dr) * w + (2 + dc)] = 1
    init[12 * w + 11] = 1
    init[12 * w + 12] = 1
    init[12 * w + 13] = 1

    toolkit = create_cellular_toolkit(backend="native")
    try:
        for name in ("conway", "highlife"):
            prep = toolkit.prepare(name, w, h, init)
            s3_ref = list(prep.run(300))
            c_conv, _ = lib.run_conventional_ca(name, init, w, h, 300)
            c_brent = lib.run_brent_ca(name, init, w, h, 300, discovery_step_budget=200)
            assert list(c_conv) == s3_ref
            assert list(c_brent.final_state) == s3_ref
            assert c_brent.accelerated is True

        # 2. Cyclic ternary 8x8 parity
        cyc_init = [(r * 3 + c) % 3 for r in range(8) for c in range(8)]
        cyc_s3 = list(toolkit.prepare("cyclic_ternary", 8, 8, cyc_init).run(150))
        cyc_conv, _ = lib.run_conventional_ca("cyclic_ternary", cyc_init, 8, 8, 150)
        cyc_brent = lib.run_brent_ca("cyclic_ternary", cyc_init, 8, 8, 150, discovery_step_budget=100)
        assert list(cyc_conv) == cyc_s3
        assert list(cyc_brent.final_state) == cyc_s3

        # 3. Rule 30 chaotic fallback parity
        r30_init = [0] * 31
        r30_init[15] = 1
        r30_s3 = list(toolkit.prepare("rule30", 31, 1, r30_init).run(80))
        r30_brent = lib.run_brent_ca("rule30", r30_init, 31, 1, 80, discovery_step_budget=25)
        assert r30_brent.accelerated is False
        assert r30_brent.fallback_reason == "NO_CYCLE_WITHIN_BUDGET"
        assert list(r30_brent.final_state) == r30_s3
    finally:
        toolkit.close()

    # 4. C11 GF(2) Rule 90 & Rule 150 parity vs Python GF(2) bitmatrix at T=10^9
    rng = random.Random(777)
    init_gf2 = [rng.randint(0, 1) for _ in range(128)]
    for rule in (90, 150):
        for boundary in ("fixed_zero", "periodic"):
            py_res = run_gf2_ca(init_gf2, rule, 10**9, boundary=boundary)
            c_res, _ = lib.run_gf2_fast_forward(init_gf2, rule, 10**9, boundary=boundary)
            assert list(c_res) == list(py_res.final_state)

    # 5. C11 scalar modular affine vs Python pow check
    c_mod = lib.run_scalar_affine_mod(3, 5, 42, 1_000_000_007, 10**9)
    py_mod = (pow(3, 10**9, 1_000_000_007) * 42 + 5 * (pow(3, 10**9, 1_000_000_007) - 1) * ((1_000_000_007 + 1) // 2)) % 1_000_000_007
    assert c_mod == py_mod


def test_strategy_selector_cost_gates_and_regimes() -> None:
    src = """
export fn affine(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 3 * x + 5
        i = i + 1
    return x
export fn main() -> i64:
    return 0
"""
    rec = predictive_analyze(src, "affine")[0]

    # Small T=10 must choose USE_CONVENTIONAL (avoid predictive setup slowdown)
    sel_small = select_ir_strategy(rec, 10)
    assert sel_small.decision == SelectorDecision.USE_CONVENTIONAL
    assert sel_small.speedup_regime == SpeedupRegime.CONVENTIONAL_FASTER_OR_FALLBACK

    # Large T=10^9 selects TRY_AFFINE_RECURRENCE with SINGLE_QUERY_SPEEDUP
    sel_big = select_ir_strategy(rec, 10**9)
    assert sel_big.decision == SelectorDecision.TRY_AFFINE_RECURRENCE
    assert sel_big.speedup_regime == SpeedupRegime.SINGLE_QUERY_SPEEDUP

    # Multi-query selects AMORTIZED_MULTI_QUERY_SPEEDUP
    sel_amort = select_ir_strategy(rec, 1000, expected_queries=20)
    assert sel_amort.decision == SelectorDecision.TRY_AFFINE_RECURRENCE
    assert sel_amort.speedup_regime == SpeedupRegime.AMORTIZED_MULTI_QUERY_SPEEDUP

    # GF(2) Rule 90 large T vs tiny T
    assert select_ca_strategy("rule90", 64, 1, 5).decision == SelectorDecision.USE_CONVENTIONAL
    sel_gf2 = select_ca_strategy("rule90", 64, 1, 100_000)
    assert sel_gf2.decision == SelectorDecision.TRY_GF2_FAST_FORWARD

    # Rule 30 never gets GF(2)
    sel_r30 = select_ca_strategy("rule30", 64, 1, 10_000)
    assert sel_r30.decision == SelectorDecision.TRY_BRENT

    # Conway warm-cache vs tiny horizon
    assert select_ca_strategy("conway", 32, 32, 10).decision == SelectorDecision.USE_CONVENTIONAL
    sel_hl_warm = select_ca_strategy("conway", 64, 64, 1000, warm_cache=True)
    assert sel_hl_warm.decision == SelectorDecision.TRY_HASHLIFE
    assert sel_hl_warm.speedup_regime == SpeedupRegime.WARM_CACHE_SPEEDUP

