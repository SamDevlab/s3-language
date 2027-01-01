"""Wave 1 scientific audit and adversarial edge-case tests for Predictive Compute V1 -> V2."""

from __future__ import annotations

import random
from array import array

from labs.predictive.predictive_compute import (
    HashlifeCacheLimitExceeded,
    HashlifeEngine,
    discover_and_verify_integer_recurrence,
    discover_recurrence_with_transient,
    run_certified_linear_recurrence,
    run_cycle_jump_brent,
    run_empirical_sequence_prediction,
    run_hashlife_finite_grid,
)


def _eca_step_fixed_zero(rule_num: int, state: array) -> array:
    n = len(state)
    out = array("q", [0]) * n
    for i in range(n):
        left = state[i - 1] if i > 0 else 0
        center = state[i]
        right = state[i + 1] if i + 1 < n else 0
        code = (left << 2) | (center << 1) | right
        out[i] = (rule_num >> code) & 1
    return out


def _conway_highlife_ref(state: list[int], w: int, h: int, steps: int, *, rule: str) -> list[int]:
    birth = {3} if rule == "conway" else {3, 6}
    cur = list(state)
    for _ in range(steps):
        nxt = [0] * (w * h)
        for r in range(h):
            for c in range(w):
                nbrs = 0
                for dr in (-1, 0, 1):
                    rr = r + dr
                    if rr < 0 or rr >= h:
                        continue
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        cc = c + dc
                        if 0 <= cc < w:
                            nbrs += cur[rr * w + cc]
                alive = cur[r * w + c]
                if alive:
                    nxt[r * w + c] = 1 if nbrs in (2, 3) else 0
                else:
                    nxt[r * w + c] = 1 if nbrs in birth else 0
        cur = nxt
    return cur


def test_brent_mutable_shared_buffer_aliasing_and_transient_edge_cases() -> None:
    # Shared mutable array reused on every step_fn call: V1 would alias tortoise/hare in Phase 2!
    shared = array("q", [0, 0])

    def mutating_map(buf: array) -> array:
        x = (buf[0] + 1) % 7
        y = (buf[1] * 2 + 1) % 7 if buf[0] < 3 else (buf[1] + 2) % 7
        shared[0] = x
        shared[1] = y
        return shared

    def pure_map(buf: array) -> array:
        x = (buf[0] + 1) % 7
        y = (buf[1] * 2 + 1) % 7 if buf[0] < 3 else (buf[1] + 2) % 7
        return array("q", [x, y])

    init = [0, 1]
    for steps in (0, 1, 2, 5, 19, 100):
        expected = array("q", init)
        for _ in range(steps):
            expected = pure_map(expected)
        res = run_cycle_jump_brent(init, mutating_map, steps, discovery_step_budget=50)
        assert list(res.final_state) == list(expected)
        if res.certificate.method_used == "cycle_jump_brent":
            assert res.certificate.details["verify_steps"] == res.certificate.details["lambda"]

    # Check step telemetry when steps <= mu (transient longer than target steps but cycle discovered first)
    def delayed_transient(buf: array) -> array:
        v = buf[0]
        if v < 10:
            return array("q", [v + 1])
        return array("q", [10 if v == 11 else 11])

    res_early = run_cycle_jump_brent([0], delayed_transient, 4, discovery_step_budget=20)
    assert list(res_early.final_state) == [4]
    assert res_early.certificate.soundness_class == "CONVENTIONAL_FALLBACK"


def test_exhaustive_small_finite_eca_brent_verification() -> None:
    # Exhaustively test every initial configuration of width=5 for Rule 110 & Rule 30
    w = 5
    for rule in (30, 110):
        for mask in range(1 << w):
            init = [(mask >> i) & 1 for i in range(w)]
            for steps in (0, 1, 9, 43):
                expected = array("q", init)
                for _ in range(steps):
                    expected = _eca_step_fixed_zero(rule, expected)
                res = run_cycle_jump_brent(
                    init,
                    lambda s, r=rule: _eca_step_fixed_zero(r, s),
                    steps,
                    discovery_step_budget=64,
                )
                assert list(res.final_state) == list(expected)


def test_hashlife_cache_limit_clear_and_random_lightcone_parity() -> None:
    # Cache limit enforcement and graceful fallback
    grid = [0] * (30 * 30)
    grid[15 * 30 + 14] = 1
    grid[15 * 30 + 15] = 1
    grid[15 * 30 + 16] = 1

    def fallback_step(buf: array) -> array:
        return array("q", _conway_highlife_ref(list(buf), 30, 30, 1, rule="conway"))

    res_capped = run_hashlife_finite_grid(
        grid, 30, 30, 6, rule="conway", fallback_step_fn=fallback_step, max_nodes=8
    )
    assert res_capped.accelerated is False
    assert res_capped.fallback_reason == "HASHLIFE_CACHE_LIMIT_EXCEEDED"
    assert list(res_capped.final_state) == _conway_highlife_ref(grid, 30, 30, 6, rule="conway")

    # Engine direct max_nodes exception + clear_caches + telemetry
    engine = HashlifeEngine(rule="conway", max_nodes=256)
    glider = {(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)}
    out = engine.advance_unbounded(glider, 8)
    assert out == {(r + 2, c + 2) for r, c in glider}
    tel = engine.telemetry()
    assert tel["interned_nodes"] > 0
    assert tel["estimated_memory_bytes"] > 0
    engine.clear_caches()
    assert engine.telemetry()["interned_nodes"] == 0
    assert engine.telemetry()["result_cache_entries"] == 0

    try:
        HashlifeEngine(rule="conway", max_nodes=4).advance_unbounded(glider, 16)
        raise AssertionError("Expected HashlifeCacheLimitExceeded")
    except HashlifeCacheLimitExceeded:
        pass

    # Random interior grids vs brute-force Conway/HighLife reference
    rng = random.Random(20261113)
    w, h = 28, 28
    for rule in ("conway", "highlife"):
        for _ in range(8):
            g = [0] * (w * h)
            for r in range(8, 20):
                for c in range(8, 20):
                    g[r * w + c] = 1 if rng.random() < 0.38 else 0
            res = run_hashlife_finite_grid(g, w, h, 5, rule=rule)
            expected = _conway_highlife_ref(g, w, h, 5, rule=rule)
            assert list(res.final_state) == expected
            assert "estimated_memory_bytes" in res.certificate.details


def test_recurrence_zero_negative_transient_and_large_index_edge_cases() -> None:
    # Degenerate all-zero sequence
    zeros = [0] * 8
    coeffs_z, reason_z = discover_and_verify_integer_recurrence(zeros, max_order=4, min_verify_tail=4)
    assert reason_z is None
    assert coeffs_z == [0]

    # Constant non-zero sequence
    consts = [42] * 8
    coeffs_c, reason_c = discover_and_verify_integer_recurrence(consts, max_order=4, min_verify_tail=4)
    assert reason_c is None
    assert coeffs_c == [1]

    # Negative coefficients: s[n] = 2*s[n-1] - 3*s[n-2]
    seq = [1, 2]
    for _ in range(15):
        seq.append(2 * seq[-1] - 3 * seq[-2])
    coeffs_neg, reason_neg = discover_and_verify_integer_recurrence(seq, max_order=4, min_verify_tail=4)
    assert reason_neg is None
    assert coeffs_neg == [2, -3]
    res_neg = run_certified_linear_recurrence(coeffs_neg, seq[:2], 14)
    assert res_neg.final_state == seq[14]

    # Delayed transient before Fibonacci onset
    fib_tail = [1, 1]
    for _ in range(14):
        fib_tail.append(fib_tail[-1] + fib_tail[-2])
    delayed = [99, -17, 555] + fib_tail
    offset, coeffs_del, reason_del = discover_recurrence_with_transient(
        delayed, max_order=4, min_verify_tail=4, max_transient=5
    )
    assert reason_del is None
    assert offset == 3
    assert coeffs_del == [1, 1]

    # Large exact Python int recurrence beyond i64 range
    emp = run_empirical_sequence_prediction(lambda: seq[:12], prefix_len=12, target_index=250)
    assert emp.certificate.details["v2_correctness_class"] == "EMPIRICALLY_SUPPORTED"
    # Verify exact arbitrary-precision term independently
    a, b = 1, 2
    for _ in range(250 - 1):
        a, b = b, 2 * b - 3 * a
    assert emp.final_state == b
