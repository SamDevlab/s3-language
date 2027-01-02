"""Scientific Workbench V9 compiler-explain telemetry engine for S3.

Runs the real S3 IR, predictive MathOptIR lowering/proof checker, Chains of
Recurrences (SCEV), AVX2/FMA auto-vectorization, and x86-64 backend cost model
+ register allocation passes on an S3 source program and emits structured
per-function and per-loop diagnostics explaining eligibility, proofs, costs,
and applied/rejected transformation reasons.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from typing import Any

from bootstrap.s3.auto_vectorize import AutoVectorizationReport, auto_vectorize_function
from bootstrap.s3.backends.x86_64 import X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation_diagnostics
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.ir import IRFunction, IRModule
from bootstrap.s3.optimizer import (
    _PassManager,
    _eliminate_dead_pure_instructions,
    _fold_constants,
    _fold_relational_memory_diamonds,
    _o1_passes,
    _remove_unreachable,
    _thread_jumps,
    optimize_ir,
    promote_scalar_memory_ir,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering
from bootstrap.s3.predictive_recognizer import analyze_ir_function
from bootstrap.s3.predictive_scev import analyze_scev_function
from bootstrap.s3.predictive_selector import select_ir_strategy, select_native_small_t_cutoff
from bootstrap.s3.ssa_optimizer.loops import discover_loop_info, hoist_readonly_vector_length_queries


def _prepare_pre_vectorize_ir(
    o0_ir: IRModule,
    *,
    is_dynamic: bool,
    allow_fp_reassociation: bool,
) -> IRModule:
    if not is_dynamic:
        passes = tuple(
            p
            for p in _o1_passes(allow_fp_reassociation=allow_fp_reassociation)
            if p.name not in {"auto-vectorize-f64-avx2", "bounded-vector-bounds-elimination"}
        )
        return _PassManager(passes).run(o0_ir)

    pre_fns = []
    for fn in o0_ir.functions:
        pre_fn = _eliminate_dead_pure_instructions(
            _fold_constants(
                promote_scalar_memory_ir(
                    _thread_jumps(
                        _remove_unreachable(
                            _fold_relational_memory_diamonds(
                                hoist_readonly_vector_length_queries(fn)[0]
                            )
                        )
                    )
                )
            )
        )
        pre_fns.append(pre_fn)
    return replace(o0_ir, functions=tuple(pre_fns))


def _explain_function_vectorization(
    pre_vec_fn: IRFunction,
    *,
    allow_fp_reassociation: bool,
) -> dict[str, Any]:
    _, report = auto_vectorize_function(
        pre_vec_fn,
        allow_fp_reassociation=allow_fp_reassociation,
        enable_avx2=True,
    )
    reassoc_unlocks = False
    if not allow_fp_reassociation and any(
        "STRICT_FP_REDUCTION_REASSOCIATION_FORBIDDEN" in reason
        for reason in report.reject_reasons
    ):
        _, relaxed_report = auto_vectorize_function(
            pre_vec_fn,
            allow_fp_reassociation=True,
            enable_avx2=True,
        )
        reassoc_unlocks = relaxed_report.applied > report.applied

    return {
        "attempted": report.attempted,
        "applied": report.applied,
        "vector_width": report.vector_width,
        "vector_isa": report.vector_isa,
        "vector_loop_count": report.vector_loop_count,
        "scalar_remainder": report.scalar_remainder,
        "reject_reasons": list(report.reject_reasons),
        "strict_fp_reassoc_unlockable": reassoc_unlocks,
        "loops": [
            {
                "header": loop.header,
                "attempted": loop.attempted,
                "applied": loop.applied,
                "vector_width": loop.vector_width,
                "vector_isa": loop.vector_isa,
                "pattern": loop.pattern,
                "reject_reason": loop.reject_reason,
            }
            for loop in report.loops
        ],
    }


def _explain_function_predictive(
    fn: IRFunction,
    *,
    lowered_set: set[str],
    skipped_map: dict[str, str],
    certs_by_fn: dict[str, dict[str, Any]],
    verdicts_by_cert: dict[str, dict[str, Any]],
    small_t_cutoff: int | None,
) -> dict[str, Any]:
    recs = analyze_ir_function(fn)
    loop_count = len(discover_loop_info(fn))
    lowered = fn.name in lowered_set
    skipped_reason = skipped_map.get(fn.name)
    cert = certs_by_fn.get(fn.name)
    verdict = verdicts_by_cert.get(cert["certificate_id"]) if cert and cert.get("certificate_id") else None

    recognized_entries = []
    for rec in recs:
        cutoff = small_t_cutoff if small_t_cutoff is not None else select_native_small_t_cutoff(rec)
        eval_steps = 1_000_000
        if rec.trip_count_bound_expr is not None and not rec.trip_count_bound_expr.param_coeffs:
            i0 = (
                rec.induction_initial_expr.const
                if rec.induction_initial_expr is not None and not rec.induction_initial_expr.param_coeffs
                else 0
            )
            step = rec.induction_step or 1
            diff = rec.trip_count_bound_expr.const - i0 + (1 if rec.trip_count_inclusive else 0)
            eval_steps = max(0, (diff + step - 1) // step) if diff > 0 and step > 0 else 0
        sel = select_ir_strategy(rec, eval_steps)
        recognized_entries.append(
            {
                "loop_header": rec.loop_header,
                "pattern_class": rec.pattern_class,
                "recognized": rec.recognized,
                "arithmetic_domain": rec.arithmetic_domain,
                "lowering_strategy": (
                    rec.math_opt_plan.verification_evidence.lowering_strategy
                    if rec.math_opt_plan is not None
                    else None
                ),
                "small_t_cutoff": cutoff,
                "selector": sel.to_dict(),
                "rejection_reason": rec.rejection_reason,
                "cost_model_features": rec.cost_model_features,
            }
        )

    if lowered:
        decision_status = "APPLIED"
        reason = f"LOWERED_WITH_{cert['method_used']}" if cert else "LOWERED"
    elif skipped_reason:
        decision_status = "REJECTED_OR_SKIPPED"
        reason = skipped_reason
    elif loop_count == 0:
        decision_status = "NO_LOOPS"
        reason = "NO_LOOPS_IN_FUNCTION"
    else:
        decision_status = "NOT_ELIGIBLE"
        reason = recs[0].rejection_reason if recs and recs[0].rejection_reason else "UNRECOGNIZED_PATTERN"

    proof_status: dict[str, Any] = {
        "certificate_id": cert["certificate_id"] if cert else None,
        "correctness_class": cert["correctness_class"] if cert else None,
        "checker_result": cert["checker_result"] if cert else None,
        "checker_accepted": verdict.get("accepted") if verdict else None,
        "checker_reason": verdict.get("rejection_reason") if verdict else None,
        "obligations_count": len(cert["obligations"]) if cert else 0,
    }

    return {
        "loop_count": loop_count,
        "eligible": any(rec.recognized for rec in recs),
        "lowered": lowered,
        "decision_status": decision_status,
        "applied_or_rejected_reason": reason,
        "proof_status": proof_status,
        "loops": recognized_entries,
    }


def _explain_backend_function(asm_fn: Any, backend: X8664Backend) -> dict[str, Any]:
    cost = evaluate_function_cost_model(asm_fn)
    alloc = analyze_allocation_diagnostics(asm_fn)
    cost_payload = asdict(cost) if is_dataclass(cost) else {}
    return {
        "hp02_scalar_promotion": cost.apply_hp02,
        "hp03_loop_bounds_elim": cost.apply_hp03,
        "hp10_licm_sinking": cost.apply_hp10,
        "cost_model_metrics": cost_payload,
        "total_vregs": alloc.total_vregs,
        "allocated_vregs": alloc.allocated_vregs,
        "stack_resident_vregs": alloc.stack_resident_vregs,
        "address_taken_vregs": alloc.address_taken_vregs,
        "f64_vregs": alloc.f64_vregs,
        "f64_xmm_allocated": alloc.f64_xmm_allocated,
        "f64_spilled": alloc.f64_spilled,
        "tmov_same_color": alloc.tmov_same_color,
        "tmov_total": alloc.tmov_total,
        "used_physical_registers": list(alloc.used_physical_registers),
    }


def explain_compilation(
    source: str,
    *,
    allow_fp_reassociation: bool = False,
    predictive_small_t_cutoff: int | None = None,
    source_name: str = "<source>",
) -> dict[str, Any]:
    """Produce structured per-function and per-loop compiler diagnostics for an S3 program."""
    comp_o0 = compile_source(source, optimization=OptimizationLevel.O0, predictive_exact=False)
    o0_ir, _ = comp_o0.require_ordinary_artifacts()
    is_dynamic = bool(
        comp_o0.semantic_model.contains_dynamic or comp_o0.semantic_model.contains_references
    )

    pre_vec_ir = _prepare_pre_vectorize_ir(
        o0_ir,
        is_dynamic=is_dynamic,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    pre_vec_by_name = {fn.name: fn for fn in pre_vec_ir.functions}

    comp_o1 = compile_source(
        source,
        optimization=OptimizationLevel.O1,
        predictive_exact=False,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    o1_ir, o1_asm = comp_o1.require_ordinary_artifacts()

    # Probe opt-in predictive lowering independently of default compilation flags
    pred_probe_ir = (
        optimize_ir(
            o0_ir,
            OptimizationLevel.O1,
            allow_fp_reassociation=allow_fp_reassociation,
            unroll_small_loops=False,
        )
        if not comp_o0.semantic_model.contains_dynamic
        else o1_ir
    )
    pred_probe_by_name = {fn.name: fn for fn in pred_probe_ir.functions}
    lowering = apply_predictive_native_lowering(
        pred_probe_ir,
        source_text=source,
        small_t_cutoff=predictive_small_t_cutoff,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    lowered_set = set(lowering.lowered_functions)
    certs_by_fn: dict[str, dict[str, Any]] = {}
    for cert in lowering.certificates:
        cd = cert.to_dict()
        details = cd.get("details", {})
        rec_info = details.get("recognizer", {}) if isinstance(details, dict) else {}
        fn_key = rec_info.get("function_name") or details.get("function_name") or details.get("function")
        if fn_key:
            certs_by_fn[fn_key] = cd
    verdicts_by_cert: dict[str, dict[str, Any]] = {}
    for v in lowering.verdicts:
        cid = getattr(getattr(v, "updated_certificate", None), "certificate_id", None)
        if cid:
            verdicts_by_cert[cid] = {
                "accepted": getattr(v, "accepted", None),
                "verified_class": getattr(v, "verified_class", None),
                "checker_result": getattr(v, "checker_result", None),
                "rejection_reason": getattr(v, "rejection_reason", None),
                "probes_run": getattr(v, "probes_run", 0),
            }

    # Map certificates to lowered functions cleanly if certificate details omitted function_name
    for fn in o1_ir.functions:
        if fn.name in lowered_set and fn.name not in certs_by_fn:
            for cert in lowering.certificates:
                cd = cert.to_dict()
                if fn.name in cd.get("transformation_id", ""):
                    certs_by_fn[fn.name] = cd
                    break

    backend = X8664Backend.scientific()
    asm_by_name = {fn.name: fn for fn in o1_asm.functions}
    native_policy = backend.explain_native_policy(o1_asm)

    fn_reports = []
    for fn in o1_ir.functions:
        ir_ins_count = sum(len(b.instructions) for b in fn.blocks)
        pre_fn = pre_vec_by_name.get(fn.name, fn)
        vec_info = _explain_function_vectorization(
            pre_fn,
            allow_fp_reassociation=allow_fp_reassociation,
        )
        pred_info = _explain_function_predictive(
            pred_probe_by_name.get(fn.name, fn),
            lowered_set=lowered_set,
            skipped_map=lowering.skipped_functions,
            certs_by_fn=certs_by_fn,
            verdicts_by_cert=verdicts_by_cert,
            small_t_cutoff=predictive_small_t_cutoff,
        )
        scev_info = analyze_scev_function(pre_fn).to_dict()
        asm_fn = asm_by_name.get(fn.name)
        backend_info = _explain_backend_function(asm_fn, backend) if asm_fn is not None else {}

        fn_reports.append(
            {
                "function_name": fn.name,
                "ir_metrics": {
                    "blocks": len(fn.blocks),
                    "instructions": ir_ins_count,
                    "parameters": len(fn.parameters),
                    "return_type": fn.return_type.value,
                },
                "predictive_recurrence": pred_info,
                "scev_chains_of_recurrences": scev_info,
                "vectorization": vec_info,
                "backend_cost_and_allocation": backend_info,
            }
        )

    total_vec_applied = sum(f["vectorization"]["applied"] for f in fn_reports)
    total_vec_attempted = sum(f["vectorization"]["attempted"] for f in fn_reports)
    total_scev_eligible = sum(f["scev_chains_of_recurrences"]["eligible_loops"] for f in fn_reports)
    total_loops = sum(
        max(f["predictive_recurrence"]["loop_count"], f["scev_chains_of_recurrences"]["loop_count"])
        for f in fn_reports
    )

    return {
        "workbench_version": "9.0",
        "command": "compiler-explain",
        "source_name": source_name,
        "default_predictive_exact": False,
        "default_allow_fp_reassociation": False,
        "requested_allow_fp_reassociation": allow_fp_reassociation,
        "native_policy_summary": asdict(native_policy) if is_dataclass(native_policy) else str(native_policy),
        "summary": {
            "function_count": len(fn_reports),
            "total_loops": total_loops,
            "predictive_lowered_functions": list(lowering.lowered_functions),
            "predictive_skipped_functions": dict(lowering.skipped_functions),
            "scev_eligible_loops": total_scev_eligible,
            "vector_loops_attempted": total_vec_attempted,
            "vector_loops_applied": total_vec_applied,
        },
        "functions": fn_reports,
    }
