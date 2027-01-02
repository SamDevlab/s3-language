"""Tests for S3 V4 verification/lowering cache invalidation, corruption recovery, and Wave 2 speedups."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import pytest

from bootstrap.s3 import pipeline
from bootstrap.s3.ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRRegister,
    IRType,
)
from bootstrap.s3.predictive_native_lowering import (
    PredictiveLoweringCache,
    apply_predictive_native_lowering,
    clear_all_predictive_caches,
    get_default_lowering_cache,
)
from bootstrap.s3.predictive_proof_checker import (
    PredictiveVerificationCache,
    verify_translation_certificate,
)
from bootstrap.s3.predictive_selector import CostModelParams
from bootstrap.s3.predictive_verifier import CorrectnessClass, hash_ir_function
from bootstrap.s3.verifier import IRVerificationError, verify_ir

_REC_SRC = """
export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut x: i64 = x0
    mut i: i64 = 0
    while i < n:
        nxt: i64 = 1664525 * x + 1013904223
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn fib_mod(n: i64, m: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        s: i64 = a + b
        q: i64 = s / m
        nxt: i64 = s - q * m
        a = b
        b = nxt
        i = i + 1
    return a

export fn main() -> i64:
    return lcg_mod(5, 1, 97) + fib_mod(5, 97)
"""


def _compile_ir(src: str = _REC_SRC):
    res = pipeline.compile_source(src, optimization="O1", predictive_exact=False)
    assert res.ir is not None
    return res.ir


def test_verification_cache_hit_miss_invalidation_and_corruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ir_mod = _compile_ir()
    lowered = apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        use_cache=False,
        verify_with_checker=True,
    )
    assert "lcg_mod" in lowered.lowered_functions
    cert = next(c for c in lowered.certificates if "lcg_mod" in c.transformation_id)
    # Strip the checker obligation added on the initial run to obtain the pre-check bound cert.
    bound_cert = replace(
        cert,
        checker_result="UNCHECKED",
        obligations=tuple(o for o in cert.obligations if o.name != "INDEPENDENT_TRANSLATION_CHECKER"),
    )
    probes = [[0, 7, 97], [1, 7, 97], [32, 7, 1_000_000_007], [5, 7, 0]]

    disk = tmp_path / "verif_cache"
    cache = PredictiveVerificationCache(disk_dir=disk)

    v1 = verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache,
    )
    assert v1.accepted is True
    assert cache.stats()["misses"] == 1
    assert cache.stats()["stores"] == 1
    v1_files = list(disk.glob("*.json"))
    assert len(v1_files) == 1
    corrupt_target = v1_files[0]

    # Warm in-memory hit
    v2 = verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache,
    )
    assert v2.accepted is True
    assert cache.stats()["hits"] == 1

    # Fresh instance reloads cleanly from disk cache
    cache2 = PredictiveVerificationCache(disk_dir=disk)
    v3 = verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache2,
    )
    assert v3.accepted is True
    assert cache2.stats()["hits"] == 1
    assert cache2.stats()["misses"] == 0

    # Invalidation: probe change, flag change, cutoff change, version change
    verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes + [[100, 7, 97]],
        cache=cache2,
    )
    assert cache2.stats()["misses"] == 1

    verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        allow_fp_reassociation=True,
        cache=cache2,
    )
    assert cache2.stats()["misses"] == 2

    verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        small_t_cutoff=128,
        cache=cache2,
    )
    assert cache2.stats()["misses"] == 3

    import bootstrap.s3.predictive_proof_checker as ppc

    monkeypatch.setattr(ppc, "CHECKER_VERSION", "s3-proof-checker-test-bump")
    verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache2,
    )
    assert cache2.stats()["misses"] == 4
    monkeypatch.undo()

    # Corrupt disk payload & ensure detection + clean recompute without crash
    assert corrupt_target.exists()
    data = json.loads(corrupt_target.read_text(encoding="utf-8"))
    data["payload"]["checker_result"] = "TAMPERED"
    corrupt_target.write_text(json.dumps(data), encoding="utf-8")

    cache3 = PredictiveVerificationCache(disk_dir=disk)
    v_recovered = verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache3,
    )
    assert v_recovered.accepted is True
    assert cache3.stats()["corruptions"] == 1
    assert cache3.stats()["misses"] == 1

    # Corrupt raw JSON syntax too
    corrupt_target.write_text("{not valid json", encoding="utf-8")
    cache4 = PredictiveVerificationCache(disk_dir=disk)
    v_recovered2 = verify_translation_certificate(
        ir_mod,
        "lcg_mod",
        bound_cert,
        target_ir=lowered.module,
        source_text=_REC_SRC,
        differential_probes=probes,
        cache=cache4,
    )
    assert v_recovered2.accepted is True
    assert cache4.stats()["corruptions"] == 1


def test_lowering_cache_hit_invalidation_corruption_and_concurrency(tmp_path: Path) -> None:
    ir_mod = _compile_ir()
    disk = tmp_path / "lower_cache"
    lcache = PredictiveLoweringCache(disk_dir=disk)
    vcache = PredictiveVerificationCache(disk_dir=tmp_path / "verif_sub")

    r1 = apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        cache=lcache,
        verification_cache=vcache,
    )
    assert set(r1.lowered_functions) == {"lcg_mod", "fib_mod"}
    assert lcache.stats()["misses"] >= 2
    assert lcache.stats()["stores"] >= 2
    r1_files = sorted(disk.glob("*.json"))
    assert len(r1_files) >= 2

    # Warm hit via fresh disk-backed instance preserves exported bit & IR SHA
    lcache2 = PredictiveLoweringCache(disk_dir=disk)
    r2 = apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        cache=lcache2,
        verification_cache=vcache,
    )
    assert r2.lowered_functions == r1.lowered_functions
    assert lcache2.stats()["hits"] == len(r1.lowered_functions) + len(r1.skipped_functions)
    for fn1, fn2 in zip(r1.module.functions, r2.module.functions, strict=True):
        assert fn1.exported == fn2.exported
        assert hash_ir_function(fn1) == hash_ir_function(fn2)

    # Invalidation on cutoff / selector / cost model change
    apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        small_t_cutoff=12,
        cache=lcache2,
        verification_cache=vcache,
    )
    assert lcache2.stats()["misses"] >= 2

    apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        costs=CostModelParams(ir_native_step_ns=99.0),
        cache=lcache2,
        verification_cache=vcache,
    )
    assert lcache2.stats()["misses"] >= 4

    # Disk tampering detection on lowering cache
    first_file = r1_files[0]
    first_file.write_text("CORRUPT_DATA", encoding="utf-8")
    lcache3 = PredictiveLoweringCache(disk_dir=disk)
    r3 = apply_predictive_native_lowering(
        ir_mod,
        source_text=_REC_SRC,
        cache=lcache3,
        verification_cache=vcache,
    )
    assert r3.lowered_functions == r1.lowered_functions
    assert lcache3.stats()["corruptions"] == 1

    # Concurrent reads/writes share cache cleanly without errors
    conc_cache = PredictiveLoweringCache(disk_dir=tmp_path / "conc_cache")

    def worker(_: int) -> tuple[str, ...]:
        res = apply_predictive_native_lowering(
            ir_mod,
            source_text=_REC_SRC,
            cache=conc_cache,
            verification_cache=vcache,
        )
        return res.lowered_functions

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(worker, range(8)))
    assert all(out == r1.lowered_functions for out in outs)


def test_f64x2_rejected_in_integer_domain_purity_scan() -> None:
    base_ir = _compile_ir("""
export fn f(n: i64) -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    while i < n:
        s = s + i
        i = i + 1
    return s

export fn main() -> i64:
    return f(5)
""")
    orig_fn = next(fn for fn in base_ir.functions if fn.name == "f")
    # Build minimal valid IRFunction containing F64X2 SPLAT in an I64 function
    vec_fn = IRFunction(
        name="f",
        parameters=orig_fn.parameters,
        return_type=IRType.I64,
        registers=(
            IRRegister(0, IRType.I64),
            IRRegister(1, IRType.F64),
            IRRegister(2, IRType.F64X2),
            IRRegister(3, IRType.I64),
        ),
        memory_objects=(),
        blocks=(
            IRBasicBlock(
                name="entry",
                instructions=(
                    IRInstruction(opcode=IROpcode.CONST, result=1, immediate=1.0),
                    IRInstruction(opcode=IROpcode.VEC_SPLAT_F64X2, result=2, operands=(1,)),
                    IRInstruction(opcode=IROpcode.CONST, result=3, immediate=0),
                    IRInstruction(opcode=IROpcode.RETURN, operands=(3,)),
                ),
            ),
        ),
        exported=True,
    )
    bad_mod = IRModule(functions=(vec_fn,))
    verify_ir(bad_mod)

    from bootstrap.s3.predictive_verifier import verify_ir_recurrence
    from bootstrap.s3.predictive_recognizer import analyze_ir_function

    rec = analyze_ir_function(orig_fn)[0]
    cert = verify_ir_recurrence(base_ir, "f", rec, transformation_id="t_f64x2_test")
    bad_cert = replace(cert, target_ir_sha=hash_ir_function(vec_fn))
    verdict = verify_translation_certificate(
        base_ir,
        "f",
        bad_cert,
        target_ir=bad_mod,
        use_cache=False,
    )
    assert verdict.accepted is False
    assert verdict.rejection_reason is not None
    assert "FLOAT_IN_INTEGER_DOMAIN" in verdict.rejection_reason


def test_bitmask_dominator_verifier_preserves_negative_checks() -> None:
    bad_use_mod = IRModule(
        functions=(
            IRFunction(
                name="bad_dom",
                parameters=(),
                return_type=IRType.I64,
                registers=(IRRegister(0, IRType.I64), IRRegister(1, IRType.TRIT)),
                memory_objects=(),
                blocks=(
                    IRBasicBlock(
                        name="entry",
                        instructions=(
                            IRInstruction(opcode=IROpcode.CONST, result=1, immediate=1),
                            IRInstruction(
                                opcode=IROpcode.BRANCH3,
                                operands=(1,),
                                targets=("left", "right", "join"),
                            ),
                        ),
                    ),
                    IRBasicBlock(
                        name="left",
                        instructions=(
                            IRInstruction(opcode=IROpcode.CONST, result=0, immediate=5),
                            IRInstruction(opcode=IROpcode.JUMP, targets=("join",)),
                        ),
                    ),
                    IRBasicBlock(
                        name="right",
                        instructions=(IRInstruction(opcode=IROpcode.JUMP, targets=("join",)),),
                    ),
                    IRBasicBlock(
                        name="join",
                        instructions=(IRInstruction(opcode=IROpcode.RETURN, operands=(0,)),),
                    ),
                ),
                exported=True,
            ),
        )
    )
    with pytest.raises(IRVerificationError, match="does not dominate"):
        verify_ir(bad_use_mod)


def test_cold_and_warm_predictive_compilation_latency_under_budget() -> None:
    clear_all_predictive_caches(include_disk=True)
    cache = get_default_lowering_cache()
    before = cache.stats()
    t0 = time.perf_counter()
    c_cold = pipeline.compile_source(_REC_SRC, optimization="O1", predictive_exact=True)
    cold_s = time.perf_counter() - t0
    assert "lcg_mod" in c_cold.predictive_lowered_functions
    assert "fib_mod" in c_cold.predictive_lowered_functions
    assert cold_s < 1.5, f"cold predictive compile regressed: {cold_s:.3f}s"
    cold_stats = cache.stats()
    assert cold_stats["misses"] - before["misses"] >= 2
    assert cold_stats["hits"] == before["hits"]

    # Take the minimum of 3 warm runs so single-sample CPU preemption under
    # parallel pytest (-n auto) does not flake while still enforcing warm < cold.
    warm_times: list[float] = []
    c_warm = None
    for _ in range(3):
        t1 = time.perf_counter()
        c_warm = pipeline.compile_source(_REC_SRC, optimization="O1", predictive_exact=True)
        warm_times.append(time.perf_counter() - t1)
    assert c_warm is not None
    assert c_warm.predictive_lowered_functions == c_cold.predictive_lowered_functions
    warm_stats = cache.stats()
    assert warm_stats["hits"] - cold_stats["hits"] >= 6, f"expected warm predictive cache hits, got {warm_stats}"
    assert min(warm_times) < cold_s, f"warm={warm_times} not faster than cold={cold_s:.4f}s"

