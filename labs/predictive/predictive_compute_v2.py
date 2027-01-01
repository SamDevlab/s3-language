"""Opt-in Verified Mathematical Execution Engine (Predictive Compute V2).

Provides opt-in S3 IR mathematical acceleration while leaving S3's default
compilation pipeline (compile_source, optimize_ir, optimize_dynamic_ir) 100%
unchanged. Every accelerated IR evaluation passes through:
  1. Static IR recognition (predictive_recognizer)
  2. Independent Proof Obligation verification (predictive_verifier)
  3. Exact evaluation (fast-doubling Fibonacci, scalar binary closed-form,
     or (d+1)x(d+1) augmented matrix exponentiation) OR safe conventional
     fallback via execute_ir.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Sequence

from bootstrap.s3.ir import IRBasicBlock, IRFunction, IRInstruction, IRModule, IROpcode
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute import PredictiveCertificate, PredictiveExecutionResult
from bootstrap.s3.predictive_recognizer import (
    ArithmeticDomain,
    RecognizerResult,
    analyze_ir_function,
)
from bootstrap.s3.predictive_selector import (
    CostModelParams,
    SelectorDecision,
    StrategySelection,
    select_ca_strategy,
    select_ir_strategy,
)
from bootstrap.s3.predictive_verifier import (
    CorrectnessClass,
    TransformationCertificate,
    eval_affine_matrix,
    eval_scalar_affine,
    fast_doubling_fib,
    hash_ir_function,
    verify_ir_recurrence,
)
from bootstrap.s3.verifier import verify_ir


def _ensure_ir_module(source_or_module: str | IRModule, optimization: str = "O1") -> IRModule:
    if isinstance(source_or_module, IRModule):
        return source_or_module
    comp = compile_source(source_or_module, optimization=optimization)
    if comp.ir is None:
        raise ValueError("Compilation did not produce an ordinary IRModule")
    return comp.ir


def predictive_analyze(
    source_or_module: str | IRModule,
    function_name: str | None = None,
    *,
    optimization: str = "O1",
) -> list[RecognizerResult]:
    """Opt-in static recognition of mathematical loop structures in S3 IR."""
    module = _ensure_ir_module(source_or_module, optimization=optimization)
    results: list[RecognizerResult] = []
    for fn in module.functions:
        if function_name is not None and fn.name != function_name:
            continue
        results.extend(analyze_ir_function(fn))
    return results


def predictive_verify(
    source_or_module: str | IRModule,
    function_name: str,
    *,
    arguments: Sequence[int] | None = None,
    arithmetic_domain: str | None = None,
    optimization: str = "O1",
) -> TransformationCertificate:
    """Opt-in verification of a recognized IR recurrence with structured proof obligations."""
    src_text = source_or_module if isinstance(source_or_module, str) else None
    module = _ensure_ir_module(source_or_module, optimization=optimization)
    recs = predictive_analyze(module, function_name, optimization=optimization)
    if not recs:
        raise ValueError(f"No loops found in function {function_name!r}")
    # Pick first recognized loop or first loop if all rejected
    chosen = next((r for r in recs if r.recognized), recs[0])
    return verify_ir_recurrence(
        module,
        function_name,
        chosen,
        concrete_arguments=arguments,
        arithmetic_domain_override=arithmetic_domain,
        source_text=src_text,
    )


def _estimate_ir_steps(fn: IRFunction, chosen: RecognizerResult | None, arguments: Sequence[int]) -> int:
    if (
        chosen is None
        or chosen.induction_initial_expr is None
        or chosen.trip_count_bound_expr is None
        or chosen.induction_step is None
        or chosen.induction_step <= 0
    ):
        return 0
    param_regs = [p.register for p in fn.parameters if not p.reference_is_slice]
    if len(param_regs) != len(arguments):
        return 0
    param_map = dict(zip(param_regs, [int(a) for a in arguments], strict=True))
    try:
        i0 = chosen.induction_initial_expr.evaluate(param_map)
        n_bound = chosen.trip_count_bound_expr.evaluate(param_map)
    except Exception:
        return 0
    diff = n_bound - i0
    if chosen.trip_count_inclusive:
        return 0 if diff < 0 else (diff // chosen.induction_step + 1)
    return 0 if diff <= 0 else ((diff + chosen.induction_step - 1) // chosen.induction_step)


def predictive_execute_ir(
    source_or_module: str | IRModule,
    function_name: str,
    arguments: Sequence[int] = (),
    *,
    arithmetic_domain: str = "AUTO",
    optimization: str = "O1",
    conventional_fallback: bool = True,
    use_selector: bool = False,
    expected_queries: int = 1,
    max_time_budget_us: float = 5_000_000.0,
    costs: CostModelParams | None = None,
) -> PredictiveExecutionResult:
    """Execute a scalar-argument S3 function via certified mathematical acceleration when safe."""
    t_total0 = time.perf_counter_ns()
    src_text = source_or_module if isinstance(source_or_module, str) else None
    module = _ensure_ir_module(source_or_module, optimization=optimization)
    functions = {fn.name: fn for fn in module.functions}
    if function_name not in functions:
        raise ValueError(f"Unknown S3 function: {function_name!r}")
    fn = functions[function_name]

    t_disc0 = time.perf_counter_ns()
    recs = analyze_ir_function(fn)
    t_disc1 = time.perf_counter_ns()

    domain_override = None if arithmetic_domain == "AUTO" else arithmetic_domain
    chosen = next((r for r in recs if r.recognized), recs[0]) if recs else None

    if chosen is None:
        t_exec0 = time.perf_counter_ns()
        if not conventional_fallback:
            raise ValueError(f"No loop recognized in {function_name!r} and conventional_fallback=False")
        val = execute_ir(module, entry=function_name, arguments=list(arguments))
        t_end = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=val,
            steps_requested=0,
            steps_executed_conventionally=0,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis="Direct S3 IR interpretation (no eligible loop)",
                soundness_class="CONVENTIONAL_FALLBACK",
            ),
            discovery_ns=t_disc1 - t_disc0,
            verification_ns=0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t_total0,
            fallback_reason="NO_LOOP_RECOGNIZED",
        )

    sel: StrategySelection | None = None
    if use_selector:
        est_steps = _estimate_ir_steps(fn, chosen, arguments)
        sel = select_ir_strategy(
            chosen,
            est_steps,
            expected_queries=expected_queries,
            max_time_budget_us=max_time_budget_us,
            costs=costs,
        )
        if (
            sel.decision in (SelectorDecision.USE_CONVENTIONAL, SelectorDecision.RESOURCE_BUDGET_EXCEEDED)
            and conventional_fallback
        ):
            t_exec0 = time.perf_counter_ns()
            val = execute_ir(module, entry=function_name, arguments=list(arguments))
            t_end = time.perf_counter_ns()
            return PredictiveExecutionResult(
                final_state=val,
                steps_requested=est_steps,
                steps_executed_conventionally=est_steps,
                accelerated=False,
                certificate=PredictiveCertificate(
                    method_used="conventional_fallback",
                    known_literature_basis="StrategySelector hard gate routed directly to conventional IR execution",
                    soundness_class="CONVENTIONAL_FALLBACK",
                    details={"selector": sel.to_dict()},
                ),
                discovery_ns=t_disc1 - t_disc0,
                verification_ns=0,
                execution_ns=t_end - t_exec0,
                total_ns=t_end - t_total0,
                fallback_reason=f"SELECTOR_{sel.decision}",
            )

    t_ver0 = time.perf_counter_ns()
    cert = verify_ir_recurrence(
        module,
        function_name,
        chosen,
        concrete_arguments=list(arguments),
        arithmetic_domain_override=domain_override,
        source_text=src_text,
    )
    t_ver1 = time.perf_counter_ns()

    param_regs = [p.register for p in fn.parameters if not p.reference_is_slice]
    param_map = dict(zip(param_regs, [int(a) for a in arguments], strict=True))

    if not cert.allows_execution() or chosen.output_state_index is None:
        if not conventional_fallback:
            raise ValueError(
                f"Proof verifier rejected acceleration ({cert.correctness_class}): {cert.counterexample}"
            )
        t_exec0 = time.perf_counter_ns()
        val = execute_ir(module, entry=function_name, arguments=list(arguments))
        t_end = time.perf_counter_ns()
        reason = "PROOF_REJECTED" if not chosen.recognized else (
            (cert.counterexample or {}).get("reason")
            or (cert.counterexample or {}).get("rejection_reason")
            or cert.correctness_class
        )
        return PredictiveExecutionResult(
            final_state=val,
            steps_requested=cert.details.get("steps", 0),
            steps_executed_conventionally=cert.details.get("steps", 0),
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis=cert.known_literature_basis,
                soundness_class="CONVENTIONAL_FALLBACK",
                details={"v2_certificate": cert.to_dict()},
            ),
            discovery_ns=t_disc1 - t_disc0,
            verification_ns=t_ver1 - t_ver0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t_total0,
            fallback_reason=str(reason),
        )

    t_exec0 = time.perf_counter_ns()
    assert chosen.induction_initial_expr is not None
    assert chosen.trip_count_bound_expr is not None
    assert chosen.induction_step is not None
    i0 = chosen.induction_initial_expr.evaluate(param_map)
    n_bound = chosen.trip_count_bound_expr.evaluate(param_map)
    diff = n_bound - i0
    if chosen.trip_count_inclusive:
        steps = 0 if diff < 0 else (diff // chosen.induction_step + 1)
    else:
        steps = 0 if diff <= 0 else ((diff + chosen.induction_step - 1) // chosen.induction_step)

    mat_a = [[cell.evaluate(param_map) for cell in row] for row in chosen.transition_matrix]
    vec_b = [expr.evaluate(param_map) for expr in chosen.affine_bias]
    x0 = [expr.evaluate(param_map) for expr in chosen.initial_state_exprs]
    mod_val = chosen.modulus_expr.evaluate(param_map) if chosen.modulus_expr is not None else None

    out_idx = chosen.output_state_index
    if chosen.specialization == "FIBONACCI_FAST_DOUBLING":
        f_n, f_n1 = fast_doubling_fib(steps, mod=mod_val)
        # initial [0, 1] gives a_T = F_T, b_T = F_{T+1}; [1, 0] gives a_T = F_{T-1}
        if x0 == [0, 1]:
            ans = f_n if out_idx == 0 else f_n1
        else:
            # fallback exact for [1, 0]
            ans = eval_affine_matrix(mat_a, vec_b, x0, steps, mod=mod_val)[out_idx]
    elif len(x0) == 1:
        ans = eval_scalar_affine(mat_a[0][0], vec_b[0], x0[0], steps, mod=mod_val)
    else:
        ans = eval_affine_matrix(mat_a, vec_b, x0, steps, mod=mod_val)[out_idx]
    t_end = time.perf_counter_ns()

    details_dict = {
        "steps": steps,
        "arithmetic_domain": cert.arithmetic_domain,
        "v2_certificate": cert.to_dict(),
    }
    if sel is not None:
        details_dict["selector"] = sel.to_dict()

    return PredictiveExecutionResult(
        final_state=ans,
        steps_requested=steps,
        steps_executed_conventionally=0,
        accelerated=steps > 0,
        certificate=PredictiveCertificate(
            method_used=cert.method_used,
            known_literature_basis=cert.known_literature_basis,
            soundness_class=cert.correctness_class,
            details=details_dict,
        ),
        discovery_ns=t_disc1 - t_disc0,
        verification_ns=t_ver1 - t_ver0,
        execution_ns=t_end - t_exec0,
        total_ns=t_end - t_total0,
        fallback_reason=None,
    )


def predictive_rewrite_constant_loop_ir(
    source_or_module: str | IRModule,
    function_name: str,
    *,
    optimization: str = "O1",
) -> tuple[IRModule, TransformationCertificate | None]:
    """Opt-in constant-trip-count IR transformation replacing a certified loop by its closed-form constant.

    Leaves the input module unmodified; returns a new verified IRModule iff the
    function takes no runtime parameters, the loop is formally proved safe under
    signed i64 (or modular), and the rewritten IR passes verify_ir().
    """
    src_text = source_or_module if isinstance(source_or_module, str) else None
    module = _ensure_ir_module(source_or_module, optimization=optimization)
    functions = {fn.name: fn for fn in module.functions}
    if function_name not in functions:
        raise ValueError(f"Unknown function {function_name!r}")
    fn = functions[function_name]
    if any(not p.reference_is_slice for p in fn.parameters):
        return module, None

    recs = analyze_ir_function(fn)
    chosen = next((r for r in recs if r.recognized), None)
    if chosen is None or chosen.output_state_index is None:
        return module, None

    cert = verify_ir_recurrence(
        module,
        function_name,
        chosen,
        concrete_arguments=(),
        source_text=src_text,
        transformation_id=f"predictive_ir_constant_fold_{function_name}",
    )
    if not cert.allows_execution():
        return module, cert

    i0 = chosen.induction_initial_expr.evaluate({})  # type: ignore[union-attr]
    n_bound = chosen.trip_count_bound_expr.evaluate({})  # type: ignore[union-attr]
    step = chosen.induction_step or 1
    diff = n_bound - i0
    steps = (0 if diff < 0 else (diff // step + 1)) if chosen.trip_count_inclusive else (0 if diff <= 0 else ((diff + step - 1) // step))
    mat_a = [[cell.evaluate({}) for cell in row] for row in chosen.transition_matrix]
    vec_b = [expr.evaluate({}) for expr in chosen.affine_bias]
    x0 = [expr.evaluate({}) for expr in chosen.initial_state_exprs]
    mod_val = chosen.modulus_expr.evaluate({}) if chosen.modulus_expr is not None else None
    ans = eval_affine_matrix(mat_a, vec_b, x0, steps, mod=mod_val)[chosen.output_state_index]

    from bootstrap.s3.ir import IRRegister
    new_blk = IRBasicBlock(
        name="entry",
        instructions=(
            IRInstruction(opcode=IROpcode.CONST, result=0, immediate=ans),
            IRInstruction(opcode=IROpcode.RETURN, operands=(0,)),
        ),
    )
    new_fn = replace(
        fn,
        registers=(IRRegister(index=0, type=fn.return_type),),
        memory_objects=(),
        blocks=(new_blk,),
    )
    new_mod = replace(
        module,
        functions=tuple(new_fn if f.name == function_name else f for f in module.functions),
    )
    verify_ir(new_mod)
    bound_cert = replace(cert, target_ir_sha=hash_ir_function(new_fn), checker_result="VERIFIED")
    return new_mod, bound_cert


def predictive_select(
    *,
    source_or_module: str | IRModule | None = None,
    function_name: str | None = None,
    steps: int = 1000,
    ca_name: str | None = None,
    width: int = 16,
    height: int = 16,
    boundary: str = "fixed_zero",
    lightcone_safe: bool = False,
    warm_cache: bool = False,
    expected_queries: int = 1,
    discovery_step_budget: int = 20_000,
):
    """Unified V2 strategy selection across IR loops and cellular automata."""
    from bootstrap.s3.predictive_selector import select_ca_strategy, select_ir_strategy

    if source_or_module is not None and function_name is not None:
        recs = predictive_analyze(source_or_module, function_name)
        if not recs:
            raise ValueError(f"No loops found in {function_name!r}")
        chosen = next((r for r in recs if r.recognized), recs[0])
        return select_ir_strategy(chosen, steps, expected_queries=expected_queries)
    if ca_name is not None:
        return select_ca_strategy(
            ca_name,
            width,
            height,
            steps,
            boundary=boundary,
            lightcone_safe=lightcone_safe,
            warm_cache=warm_cache,
            expected_queries=expected_queries,
            discovery_step_budget=discovery_step_budget,
        )
    raise ValueError("Specify either (source_or_module, function_name) or ca_name")


def _attach_selector_details(
    res: PredictiveExecutionResult,
    sel: StrategySelection,
    *,
    fallback_reason: str | None = None,
) -> PredictiveExecutionResult:
    new_details = dict(res.certificate.details)
    new_details["selector"] = sel.to_dict()
    new_cert = replace(res.certificate, details=new_details)
    return replace(
        res,
        certificate=new_cert,
        fallback_reason=fallback_reason if fallback_reason is not None else res.fallback_reason,
    )


def _run_conventional_c11_ca(
    ca_name: str,
    ca_initial_state: Sequence[int],
    width: int,
    height: int,
    steps: int,
    sel: StrategySelection | None = None,
    fallback_reason: str | None = None,
) -> PredictiveExecutionResult:
    from labs.predictive.predictive_native import get_native_predictive_library

    t0 = time.perf_counter_ns()
    arr, c_ns = get_native_predictive_library().run_conventional_ca(
        ca_name, ca_initial_state, width, height, steps
    )
    t1 = time.perf_counter_ns()
    details: dict[str, object] = {}
    if sel is not None:
        details["selector"] = sel.to_dict()
    return PredictiveExecutionResult(
        final_state=arr,
        steps_requested=steps,
        steps_executed_conventionally=steps,
        accelerated=False,
        certificate=PredictiveCertificate(
            method_used="c11_conventional",
            known_literature_basis="Compiled C11 -O3 direct conventional stepping",
            soundness_class="CONVENTIONAL_FALLBACK",
            details=details,
        ),
        discovery_ns=0,
        verification_ns=0,
        execution_ns=c_ns,
        total_ns=t1 - t0,
        fallback_reason=fallback_reason,
    )


def predictive_execute(
    target: str | IRModule,
    *,
    function_name: str | None = None,
    arguments: Sequence[int] = (),
    arithmetic_domain: str = "AUTO",
    ca_initial_state: Sequence[int] | None = None,
    width: int = 16,
    height: int = 16,
    steps: int = 0,
    boundary: str = "fixed_zero",
    backend: str = "auto",
    discovery_step_budget: int = 20_000,
    warm_cache: bool = False,
    expected_queries: int = 1,
    max_time_budget_us: float = 5_000_000.0,
    costs: CostModelParams | None = None,
) -> PredictiveExecutionResult:
    """Unified V2/V3 opt-in predictive execution entrypoint hard-gated on StrategySelector."""
    if isinstance(target, IRModule) or function_name is not None:
        assert function_name is not None
        if backend == "conventional":
            t0 = time.perf_counter_ns()
            module = _ensure_ir_module(target)
            val = execute_ir(module, entry=function_name, arguments=list(arguments))
            t1 = time.perf_counter_ns()
            return PredictiveExecutionResult(
                final_state=val,
                steps_requested=0,
                steps_executed_conventionally=0,
                accelerated=False,
                certificate=PredictiveCertificate(
                    method_used="conventional_fallback",
                    known_literature_basis="Explicit backend='conventional' IR execution",
                    soundness_class="CONVENTIONAL_FALLBACK",
                ),
                discovery_ns=0,
                verification_ns=0,
                execution_ns=t1 - t0,
                total_ns=t1 - t0,
                fallback_reason="EXPLICIT_CONVENTIONAL_BACKEND",
            )
        return predictive_execute_ir(
            target,
            function_name,
            arguments=arguments,
            arithmetic_domain=arithmetic_domain,
            use_selector=(backend == "auto"),
            expected_queries=expected_queries,
            max_time_budget_us=max_time_budget_us,
            costs=costs,
        )

    assert ca_initial_state is not None
    ca_name = target

    if backend == "conventional":
        return _run_conventional_c11_ca(
            ca_name, ca_initial_state, width, height, steps, fallback_reason="EXPLICIT_CONVENTIONAL_BACKEND"
        )

    safe = False
    if ca_name in {"conway", "highlife"}:
        from labs.predictive.predictive_compute import check_finite_boundary_lightcone_safety

        safe, _ = check_finite_boundary_lightcone_safety(ca_initial_state, width, height, steps)

    _GF2_RULE_MAP = {"rule60": 60, "rule90": 90, "rule102": 102, "rule150": 150}

    # Explicit backend overrides bypass automatic strategy choice cleanly when requested
    if backend == "gf2" and ca_name in _GF2_RULE_MAP:
        from labs.predictive.predictive_gf2 import run_gf2_ca

        return run_gf2_ca(ca_initial_state, _GF2_RULE_MAP[ca_name], steps, boundary=boundary)
    if backend == "gf2_s3" and ca_name in _GF2_RULE_MAP and boundary == "periodic":
        from labs.predictive.predictive_gf2_s3 import get_s3_gf2_library

        return get_s3_gf2_library().run_gf2_circulant_fast_forward(
            ca_initial_state, _GF2_RULE_MAP[ca_name], steps
        )
    if backend in {"hashlife", "hashlife_v2"} and ca_name in {"conway", "highlife"}:
        if backend == "hashlife" and safe:
            from labs.predictive.predictive_compute import run_hashlife_finite_grid

            return run_hashlife_finite_grid(ca_initial_state, width, height, steps, rule=ca_name)
        from labs.predictive.predictive_hashlife_v2 import run_hashlife_v2_finite_grid

        return run_hashlife_v2_finite_grid(ca_initial_state, width, height, steps, rule=ca_name)
    if backend in {"c11", "brent"}:
        from labs.predictive.predictive_native import get_native_predictive_library

        return get_native_predictive_library().run_brent_ca(
            ca_name, ca_initial_state, width, height, steps, discovery_step_budget=discovery_step_budget
        )

    initial_density = (
        sum(1 for v in ca_initial_state if v) / max(width * height, 1)
        if ca_initial_state is not None
        else None
    )
    sel = select_ca_strategy(
        ca_name,
        width,
        height,
        steps,
        boundary=boundary,
        lightcone_safe=safe,
        warm_cache=warm_cache,
        expected_queries=expected_queries,
        native_available=True,
        discovery_step_budget=discovery_step_budget,
        initial_density=initial_density,
        costs=costs,
    )

    if sel.decision in (SelectorDecision.USE_CONVENTIONAL, SelectorDecision.RESOURCE_BUDGET_EXCEEDED):
        return _run_conventional_c11_ca(
            ca_name,
            ca_initial_state,
            width,
            height,
            steps,
            sel=sel,
            fallback_reason=f"SELECTOR_{sel.decision}",
        )

    if sel.decision == SelectorDecision.TRY_GF2_FAST_FORWARD and ca_name in _GF2_RULE_MAP:
        from labs.predictive.predictive_gf2 import run_gf2_ca

        res = run_gf2_ca(ca_initial_state, _GF2_RULE_MAP[ca_name], steps, boundary=boundary)
        return _attach_selector_details(res, sel)

    if sel.decision == SelectorDecision.TRY_HASHLIFE and ca_name in {"conway", "highlife"}:
        if safe:
            from labs.predictive.predictive_compute import run_hashlife_finite_grid

            res = run_hashlife_finite_grid(ca_initial_state, width, height, steps, rule=ca_name)
        else:
            from labs.predictive.predictive_hashlife_v2 import run_hashlife_v3_finite_grid

            res = run_hashlife_v3_finite_grid(ca_initial_state, width, height, steps, rule=ca_name)
        return _attach_selector_details(res, sel)

    from labs.predictive.predictive_native import get_native_predictive_library

    budget = sel.discovery_step_budget if sel.decision == SelectorDecision.TRY_BRENT else discovery_step_budget
    res = get_native_predictive_library().run_brent_ca(
        ca_name, ca_initial_state, width, height, steps, discovery_step_budget=budget
    )
    return _attach_selector_details(res, sel)

