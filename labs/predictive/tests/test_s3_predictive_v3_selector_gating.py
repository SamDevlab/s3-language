"""Wave 6 tests (AV3-007): Empirically calibrated StrategySelector & hard execution gating."""

from __future__ import annotations

from labs.predictive import predictive_compute_v2 as pc2
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute_v2 import predictive_execute, predictive_select
from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering
from bootstrap.s3.predictive_selector import (
    CostModelParams,
    SelectorDecision,
    select_ca_strategy,
    select_ir_strategy,
    select_native_small_t_cutoff,
)
from bootstrap.s3.predictive_verifier import CorrectnessClass

IR_SRC = """
export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn main() -> i64:
    return 0
"""

STATIC_LOOP_SRC = """
export fn sum_const_small() -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < 10:
        s = s + i
        i = i + 1
    return s

export fn sum_const_big() -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < 1000:
        s = s + i
        i = i + 1
    return s

export fn main() -> i64:
    return sum_const_small() + sum_const_big()
"""


def test_calibrated_cost_model_reflects_wsl2_hardware_measurements() -> None:
    params = CostModelParams()
    assert params.ir_step_us >= 40.0
    assert params.ir_discovery_verify_us >= 3000.0
    assert params.c11_ca2d_step_per_cell_us > params.c11_ca_step_per_cell_us
    assert params.hashlife_cold_setup_us >= 1000.0

    # Short IR horizon (n=25) -> USE_CONVENTIONAL; large IR horizon (n=10^9) -> TRY_AFFINE_RECURRENCE
    sel_short = predictive_select(source_or_module=IR_SRC, function_name="lcg_mod", steps=25)
    assert sel_short.decision == SelectorDecision.USE_CONVENTIONAL
    sel_long = predictive_select(source_or_module=IR_SRC, function_name="lcg_mod", steps=10**9)
    assert sel_long.decision == SelectorDecision.TRY_AFFINE_RECURRENCE

    # 12x12 Conway at T=120 chooses C11 Brent over cold Hashlife V2
    sel_12 = select_ca_strategy("conway", 12, 12, 120)
    assert sel_12.decision == SelectorDecision.TRY_BRENT


def test_predictive_execute_hard_gates_ir_on_selector_decision(monkeypatch) -> None:
    comp = compile_source(IR_SRC, optimization="O1")
    assert comp.ir is not None

    # Spy on verify_ir_recurrence to prove short horizon truly bypasses proof/closed-form path
    orig_verify = pc2.verify_ir_recurrence
    verify_calls: list[str] = []

    def spy_verify(*args, **kwargs):
        verify_calls.append(str(args[1]))
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(pc2, "verify_ir_recurrence", spy_verify)

    short_res = predictive_execute(comp.ir, function_name="lcg_mod", arguments=[25, 7, 1_000_000_007])
    assert verify_calls == []
    assert short_res.accelerated is False
    assert short_res.steps_executed_conventionally == 25
    assert short_res.certificate.method_used == "conventional_fallback"
    assert short_res.certificate.soundness_class == "CONVENTIONAL_FALLBACK"
    assert short_res.fallback_reason == "SELECTOR_USE_CONVENTIONAL"
    assert short_res.certificate.details["selector"]["decision"] == SelectorDecision.USE_CONVENTIONAL
    assert short_res.final_state == execute_ir(comp.ir, entry="lcg_mod", arguments=[25, 7, 1_000_000_007])

    # Tiny max_time_budget_us triggers RESOURCE_BUDGET_EXCEEDED -> conventional execution
    budget_res = predictive_execute(
        comp.ir,
        function_name="lcg_mod",
        arguments=[200, 7, 1_000_000_007],
        max_time_budget_us=10.0,
    )
    assert verify_calls == []
    assert budget_res.accelerated is False
    assert budget_res.fallback_reason == "SELECTOR_RESOURCE_BUDGET_EXCEEDED"
    assert budget_res.final_state == execute_ir(comp.ir, entry="lcg_mod", arguments=[200, 7, 1_000_000_007])

    # Large horizon passes selector gate and executes exact O(log T) math
    long_res = predictive_execute(comp.ir, function_name="lcg_mod", arguments=[10**9, 7, 1_000_000_007])
    assert len(verify_calls) == 1
    assert long_res.accelerated is True
    assert long_res.certificate.details["selector"]["decision"] == SelectorDecision.TRY_AFFINE_RECURRENCE


def test_predictive_execute_hard_gates_ca_on_selector_decision(monkeypatch) -> None:
    from labs.predictive import predictive_gf2
    from labs.predictive import predictive_hashlife_v2

    # Ensure Hashlife / GF(2) are NOT called when selector says USE_CONVENTIONAL
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Selector chose USE_CONVENTIONAL; predictive CA kernel must not run")

    monkeypatch.setattr(predictive_gf2, "run_gf2_ca", fail_if_called)
    monkeypatch.setattr(predictive_hashlife_v2, "run_hashlife_v2_finite_grid", fail_if_called)
    monkeypatch.setattr(predictive_hashlife_v2, "run_hashlife_v3_finite_grid", fail_if_called)

    init_1d = [0] * 64
    init_1d[32] = 1
    res_1d = predictive_execute("rule90", ca_initial_state=init_1d, width=64, height=1, steps=5)
    assert res_1d.accelerated is False
    assert res_1d.steps_executed_conventionally == 5
    assert res_1d.certificate.method_used == "c11_conventional"
    assert res_1d.fallback_reason == "SELECTOR_USE_CONVENTIONAL"
    assert res_1d.certificate.details["selector"]["decision"] == SelectorDecision.USE_CONVENTIONAL

    init_2d = [0] * (32 * 32)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        init_2d[(10 + dr) * 32 + (10 + dc)] = 1
    res_2d = predictive_execute("conway", ca_initial_state=init_2d, width=32, height=32, steps=10)
    assert res_2d.accelerated is False
    assert res_2d.steps_executed_conventionally == 10
    assert res_2d.certificate.method_used == "c11_conventional"
    assert res_2d.fallback_reason == "SELECTOR_USE_CONVENTIONAL"

    # 12x12 glider at T=120 uses TRY_BRENT (faster than Hashlife V2) and matches conventional C11 state
    g12 = [0] * (12 * 12)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        g12[(8 + dr) * 12 + (8 + dc)] = 1
    res_brent = predictive_execute("conway", ca_initial_state=g12, width=12, height=12, steps=120)
    res_conv = predictive_execute("conway", ca_initial_state=g12, width=12, height=12, steps=120, backend="conventional")
    assert res_brent.certificate.method_used == "c11_cycle_jump_brent"
    assert res_brent.accelerated is True
    assert list(res_brent.final_state) == list(res_conv.final_state)


def test_native_lowering_calibrated_cutoff_and_static_small_t_skip() -> None:
    comp_math = compile_source(IR_SRC, optimization="O1", predictive_exact=True)
    assert "lcg_mod" in comp_math.predictive_lowered_functions
    cert_lcg = [c for c in comp_math.predictive_certificates if c.transformation_id == "predictive_native_ir_lcg_mod_v3"][0]
    cutoff = select_native_small_t_cutoff()
    assert cutoff >= 16
    assert any(p.startswith("selector_small_T_cutoff=40") or p.startswith("selector_small_T_cutoff=32") or p.startswith("selector_small_T_cutoff=48") for p in cert_lcg.preconditions)

    comp_static = compile_source(STATIC_LOOP_SRC, optimization="O1")
    assert comp_static.ir is not None
    res = apply_predictive_native_lowering(comp_static.ir, source_text=STATIC_LOOP_SRC)
    assert "sum_const_small" not in res.lowered_functions
    assert "SELECTOR_USE_CONVENTIONAL_STATIC_SMALL_T" in res.skipped_functions.get("sum_const_small", "")
    assert "sum_const_big" in res.lowered_functions
    assert execute_ir(res.module, entry="sum_const_small", arguments=[]) == 45
    assert execute_ir(res.module, entry="sum_const_big", arguments=[]) == (1000 * 999) // 2

