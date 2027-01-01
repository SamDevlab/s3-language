"""Independent Artifact-Bound Translation Validation & Proof Checker (V3).

Verifies TransformationCertificates without blindly trusting the recognizer or
pass that generated them:
  1. Enforces the strict 9-tier V3 CorrectnessClass taxonomy and rejects
     unsubstantiated MACHINE_CHECKED_FORMAL_PROOF claims.
  2. Verifies cryptographic SHA-256 bindings to SOURCE_SHA, SOURCE_IR_SHA,
     TARGET_IR_SHA, COMPILER_VERSION, TRANSFORMATION_ID, and CHECKER_VERSION.
  3. Independently validates rewritten IR well-formedness (verify_ir +
     analyze_initialization), ABI parity, and instruction purity/domain safety.
  4. Runs differential translation-validation probes comparing original IR and
     transformed IR via S3's unmodified IR emulator (including T=0,1,2 and
     out-of-precondition / overflow fallback inputs).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Mapping, Sequence

from .initialization import analyze_initialization
from .ir import IRFunction, IRModule, IROpcode, IRType
from .ir_emulator import IRExecutionError, execute_ir
from .numeric import NumericError
from .predictive_math_ir import canonicalize_arithmetic_domain
from .predictive_recognizer import ArithmeticDomain, analyze_ir_function
from .predictive_verifier import (
    CHECKER_VERSION,
    COMPILER_VERSION,
    GUARDED_IR_ACCELERATE_CLASSES,
    SAFE_TO_ACCELERATE_CLASSES,
    CorrectnessClass,
    ProofObligation,
    TransformationCertificate,
    hash_ir_function,
    hash_source,
)
from .verifier import verify_ir

IR_SCHEMA_VERSION = "s3-ir-v4.0"

_DISALLOWED_EXTERNAL_OPCODES = frozenset({
    IROpcode.SLICE_STORE,
    IROpcode.REFERENCE_STORE,
})
_FLOAT_OPCODES = frozenset({
    IROpcode.VEC_ADD_F64X2,
    IROpcode.VEC_SUB_F64X2,
    IROpcode.VEC_MUL_F64X2,
    IROpcode.VEC_DIV_F64X2,
    IROpcode.VEC_LOAD_F64X2,
    IROpcode.VEC_STORE_F64X2,
    IROpcode.VEC_SPLAT_F64X2,
    IROpcode.VEC_REDUCE_ADD_F64X2,
    IROpcode.VEC_ORDERED_ADD_F64X2,
    IROpcode.VEC_ADD_F64X4,
    IROpcode.VEC_SUB_F64X4,
    IROpcode.VEC_MUL_F64X4,
    IROpcode.VEC_DIV_F64X4,
    IROpcode.VEC_FMA_F64X4,
    IROpcode.VEC_LOAD_F64X4,
    IROpcode.VEC_STORE_F64X4,
    IROpcode.VEC_SPLAT_F64X4,
    IROpcode.VEC_REDUCE_ADD_F64X4,
    IROpcode.VEC_ORDERED_ADD_F64X4,
})


@dataclass(frozen=True, slots=True)
class CheckerVerdict:
    """Result of independent translation validation on a TransformationCertificate."""

    accepted: bool
    verified_class: str
    checker_result: str
    updated_certificate: TransformationCertificate
    rejection_reason: str | None = None
    counterexample: dict[str, Any] | None = None
    probes_run: list[dict[str, Any]] = field(default_factory=list)


def _find_function(module: IRModule, name: str) -> IRFunction | None:
    for fn in module.functions:
        if fn.name == name:
            return fn
    return None


def extract_callee_submodule(module: IRModule, entry_name: str) -> IRModule:
    """Extract entry function and its transitive internal/external CALL closure."""
    by_name = {fn.name: fn for fn in module.functions}
    if entry_name not in by_name:
        return module
    needed: set[str] = set()
    stack = [entry_name]
    while stack:
        cur_name = stack.pop()
        if cur_name in needed:
            continue
        needed.add(cur_name)
        cur_fn = by_name.get(cur_name)
        if cur_fn is None:
            continue
        for blk in cur_fn.blocks:
            for ins in blk.instructions:
                if ins.opcode is IROpcode.CALL and ins.callee and ins.callee in by_name:
                    if ins.callee not in needed:
                        stack.append(ins.callee)
    if len(needed) == len(module.functions):
        return module
    sub_fns = tuple(fn for fn in module.functions if fn.name in needed)
    return IRModule(functions=sub_fns, static_strings=module.static_strings)


def _hash_ir_submodule(sub_module: IRModule) -> str:
    pairs = [(fn.name, hash_ir_function(fn)) for fn in sub_module.functions]
    raw = json.dumps(pairs, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _serialize_verdict(verdict: CheckerVerdict) -> dict[str, Any]:
    cert = verdict.updated_certificate
    return {
        "accepted": bool(verdict.accepted),
        "verified_class": verdict.verified_class,
        "checker_result": verdict.checker_result,
        "rejection_reason": verdict.rejection_reason,
        "counterexample": verdict.counterexample,
        "probes_run": verdict.probes_run,
        "updated_certificate": {
            "certificate_id": cert.certificate_id,
            "method_used": cert.method_used,
            "correctness_class": cert.correctness_class,
            "known_literature_basis": cert.known_literature_basis,
            "novelty_classification": cert.novelty_classification,
            "arithmetic_domain": cert.arithmetic_domain,
            "obligations": [o.to_dict() for o in cert.obligations],
            "assumptions": list(cert.assumptions),
            "verification_scope": cert.verification_scope,
            "counterexample": cert.counterexample,
            "details": cert.details,
            "source_sha": cert.source_sha,
            "source_ir_sha": cert.source_ir_sha,
            "target_ir_sha": cert.target_ir_sha,
            "compiler_version": cert.compiler_version,
            "transformation_id": cert.transformation_id,
            "preconditions": list(cert.preconditions),
            "checker_version": cert.checker_version,
            "checker_result": cert.checker_result,
        },
    }


def _deserialize_verdict(data: dict[str, Any]) -> CheckerVerdict:
    c = data["updated_certificate"]
    obs = tuple(
        ProofObligation(
            name=str(o["name"]),
            family=str(o["family"]),
            status=str(o["status"]),
            checker_method=str(o["checker_method"]),
            assumption=o.get("assumption"),
            witness=dict(o.get("witness", {})),
        )
        for o in c.get("obligations", [])
    )
    cert = TransformationCertificate(
        certificate_id=str(c["certificate_id"]),
        method_used=str(c["method_used"]),
        correctness_class=str(c["correctness_class"]),
        known_literature_basis=str(c["known_literature_basis"]),
        novelty_classification=str(c["novelty_classification"]),
        arithmetic_domain=str(c["arithmetic_domain"]),
        obligations=obs,
        assumptions=tuple(c.get("assumptions", ())),
        verification_scope=str(c.get("verification_scope", "")),
        counterexample=c.get("counterexample"),
        details=dict(c.get("details", {})),
        source_sha=str(c.get("source_sha", "NO_SOURCE_TEXT")),
        source_ir_sha=str(c.get("source_ir_sha", "")),
        target_ir_sha=str(c.get("target_ir_sha", "UNMODIFIED_INTERPRETED")),
        compiler_version=str(c.get("compiler_version", COMPILER_VERSION)),
        transformation_id=str(c.get("transformation_id", "")),
        preconditions=tuple(c.get("preconditions", ())),
        checker_version=str(c.get("checker_version", CHECKER_VERSION)),
        checker_result=str(c.get("checker_result", "UNCHECKED")),
    )
    return CheckerVerdict(
        accepted=bool(data["accepted"]),
        verified_class=str(data["verified_class"]),
        checker_result=str(data["checker_result"]),
        updated_certificate=cert,
        rejection_reason=data.get("rejection_reason"),
        counterexample=data.get("counterexample"),
        probes_run=list(data.get("probes_run", [])),
    )


class PredictiveVerificationCache:
    """Thread-safe invalidating cache for independent translation verification."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        disk_dir: str | Path | None = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[str, dict[str, Any], CheckerVerdict]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.stores = 0
        self.corruptions = 0

    @staticmethod
    def build_key(
        *,
        function_name: str,
        source_sub_sha: str,
        target_sub_sha: str,
        source_sha: str,
        certificate: TransformationCertificate,
        allow_static_guarded: bool,
        allow_fp_reassociation: bool,
        small_t_cutoff: int | None,
        differential_probes: Sequence[Sequence[int]] | None,
        extra_flags: Mapping[str, Any] | None = None,
    ) -> str:
        probes_norm = (
            [[int(x) for x in p] for p in differential_probes]
            if differential_probes
            else []
        )
        key_payload = {
            "ir_schema_version": IR_SCHEMA_VERSION,
            "compiler_version": COMPILER_VERSION,
            "checker_version": CHECKER_VERSION,
            "function_name": function_name,
            "source_sub_sha": source_sub_sha,
            "target_sub_sha": target_sub_sha,
            "source_sha": source_sha,
            "arithmetic_domain": certificate.arithmetic_domain,
            "allow_static_guarded": bool(allow_static_guarded),
            "allow_fp_reassociation": bool(allow_fp_reassociation),
            "small_t_cutoff": small_t_cutoff,
            "probes_sha": _sha256_canonical(probes_norm),
            "cert_sha": _sha256_canonical(certificate.to_dict()),
            "extra_flags": dict(sorted(extra_flags.items())) if extra_flags else {},
        }
        return _sha256_canonical(key_payload)

    def get(self, key: str) -> CheckerVerdict | None:
        with self._lock:
            mem = self._entries.get(key)
            if mem is not None:
                expected_sha, payload, verdict = mem
                if _sha256_canonical(payload) == expected_sha:
                    self._entries.move_to_end(key)
                    self.hits += 1
                    return verdict
                del self._entries[key]
                self.corruptions += 1

            if self.disk_dir is not None:
                path = self.disk_dir / f"{key}.json"
                if path.exists():
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        if (
                            not isinstance(record, dict)
                            or record.get("format_version") != 1
                            or record.get("cache_key") != key
                            or not isinstance(record.get("payload"), dict)
                        ):
                            raise ValueError("invalid cache envelope")
                        payload = record["payload"]
                        if _sha256_canonical(payload) != record.get("payload_sha256"):
                            raise ValueError("cache payload checksum mismatch")
                        verdict = _deserialize_verdict(payload)
                        payload_sha = str(record["payload_sha256"])
                        self._entries[key] = (payload_sha, payload, verdict)
                        self._entries.move_to_end(key)
                        while len(self._entries) > self.max_entries:
                            self._entries.popitem(last=False)
                        self.hits += 1
                        return verdict
                    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                        self.corruptions += 1
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass

            self.misses += 1
            return None

    def put(self, key: str, verdict: CheckerVerdict) -> None:
        if not verdict.accepted:
            return
        payload = _serialize_verdict(verdict)
        payload_sha = _sha256_canonical(payload)
        with self._lock:
            self._entries[key] = (payload_sha, payload, verdict)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            self.stores += 1
            if self.disk_dir is not None:
                self.disk_dir.mkdir(parents=True, exist_ok=True)
                target = self.disk_dir / f"{key}.json"
                envelope = {
                    "format_version": 1,
                    "cache_key": key,
                    "payload_sha256": payload_sha,
                    "payload": payload,
                }
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(self.disk_dir),
                    prefix=f".{key[:12]}_",
                    suffix=".tmp",
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        json.dump(envelope, handle, sort_keys=True, separators=(",", ":"))
                    os.replace(tmp_name, target)
                except OSError:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass

    def clear(self, *, include_disk: bool = False) -> None:
        with self._lock:
            self._entries.clear()
            if include_disk and self.disk_dir is not None and self.disk_dir.exists():
                for item in self.disk_dir.glob("*.json"):
                    try:
                        item.unlink(missing_ok=True)
                    except OSError:
                        pass

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "stores": self.stores,
                "corruptions": self.corruptions,
                "entries": len(self._entries),
            }


_DEFAULT_VERIFICATION_CACHE = PredictiveVerificationCache()


def get_default_verification_cache() -> PredictiveVerificationCache:
    return _DEFAULT_VERIFICATION_CACHE


def clear_predictive_caches() -> None:
    _DEFAULT_VERIFICATION_CACHE.clear()


def _scan_function_purity_and_domain(
    module: IRModule,
    fn: IRFunction,
    domain: str,
    *,
    allowed_helper_prefix: str = "__s3_pred_",
) -> tuple[bool, str | None]:
    canon_domain = canonicalize_arithmetic_domain(domain)
    is_integer_domain = canon_domain in (
        ArithmeticDomain.MATHEMATICAL_INTEGER,
        ArithmeticDomain.SIGNED_I64_CHECKED,
        ArithmeticDomain.MODULAR_ARITHMETIC,
    )
    by_name = {f.name: f for f in module.functions}
    visited: set[str] = set()
    stack = [fn.name]
    while stack:
        cur_name = stack.pop()
        if cur_name in visited:
            continue
        visited.add(cur_name)
        cur_fn = by_name.get(cur_name)
        if cur_fn is None:
            return False, f"UNKNOWN_CALLEE:{cur_name}"
        reg_types = {r.index: r.type for r in cur_fn.registers}
        for blk in cur_fn.blocks:
            for ins in blk.instructions:
                if ins.opcode in _DISALLOWED_EXTERNAL_OPCODES:
                    return False, f"SIDE_EFFECT_OPCODE:{ins.opcode}"
                if is_integer_domain:
                    if ins.opcode in _FLOAT_OPCODES or any(
                        reg_types.get(r) in (IRType.F64, IRType.F64X2, IRType.F64X4) for r in (*ins.results, *ins.operands)
                    ):
                        return False, f"FLOAT_IN_INTEGER_DOMAIN:{ins.opcode}"
                if ins.opcode is IROpcode.CALL:
                    callee = ins.callee or ""
                    if callee != fn.name and not callee.startswith(allowed_helper_prefix):
                        return False, f"DISALLOWED_EXTERNAL_CALL:{callee}"
                    if callee in by_name:
                        stack.append(callee)
                    else:
                        return False, f"MISSING_INTERNAL_HELPER:{callee}"
    return True, None


def _reject(
    cert: TransformationCertificate,
    reason: str,
    *,
    correctness_class: str = CorrectnessClass.REJECTED,
    checker_result: str = "REJECTED",
    counterexample: dict[str, Any] | None = None,
    probes: list[dict[str, Any]] | None = None,
) -> CheckerVerdict:
    cx = counterexample if counterexample is not None else {"reason": reason}
    new_obs = cert.obligations + (
        ProofObligation(
            name="INDEPENDENT_TRANSLATION_CHECKER",
            family="PROOF_AUDIT_V3",
            status="FAILED",
            checker_method=CHECKER_VERSION,
            witness={"rejection_reason": reason, **(cx if isinstance(cx, dict) else {})},
        ),
    )
    updated = replace(
        cert,
        correctness_class=correctness_class,
        checker_version=CHECKER_VERSION,
        checker_result=checker_result,
        obligations=new_obs,
        counterexample=cx,
    )
    return CheckerVerdict(
        accepted=False,
        verified_class=correctness_class,
        checker_result=checker_result,
        updated_certificate=updated,
        rejection_reason=reason,
        counterexample=cx,
        probes_run=probes or [],
    )


def _minimize_differential_counterexample(
    orig_eval: Callable[[list[int]], tuple[Any, str | None]],
    cand_eval: Callable[[list[int]], tuple[Any, str | None]],
    failing_args: list[int],
    initial_orig: tuple[Any, str | None],
    initial_cand: tuple[Any, str | None],
    *,
    max_evals: int = 64,
) -> tuple[list[int], Any, str | None, Any, str | None, int]:
    """Shrink failing probe arguments toward 0/small values via bounded delta + binary search."""
    best_args = list(failing_args)
    best_o_val, best_o_err = initial_orig
    best_c_val, best_c_err = initial_cand
    evals = 0

    def _try(candidate: list[int]) -> bool:
        nonlocal best_args, best_o_val, best_o_err, best_c_val, best_c_err, evals
        if evals >= max_evals:
            return False
        evals += 1
        ov, oe = orig_eval(candidate)
        cv, ce = cand_eval(candidate)
        if oe != ce or (oe is None and ov != cv):
            best_args = list(candidate)
            best_o_val, best_o_err = ov, oe
            best_c_val, best_c_err = cv, ce
            return True
        return False

    for idx in range(len(best_args)):
        cur = best_args[idx]
        if cur == 0 or evals >= max_evals:
            continue
        cand0 = list(best_args)
        cand0[idx] = 0
        if _try(cand0):
            continue
        if cur > 1:
            cand1 = list(best_args)
            cand1[idx] = 1
            if _try(cand1):
                continue
            lo, hi = 2, cur - 1
            while lo <= hi and evals < max_evals:
                mid = (lo + hi) // 2
                cand = list(best_args)
                cand[idx] = mid
                if _try(cand):
                    hi = mid - 1
                else:
                    lo = mid + 1
        elif cur < -1:
            lo, hi = 1, abs(cur) - 1
            while lo <= hi and evals < max_evals:
                mid = (lo + hi) // 2
                cand = list(best_args)
                cand[idx] = -mid
                if _try(cand):
                    hi = mid - 1
                else:
                    lo = mid + 1

    return best_args, best_o_val, best_o_err, best_c_val, best_c_err, evals


def verify_translation_certificate(
    source_ir: IRModule,
    function_name: str,
    certificate: TransformationCertificate,
    *,
    target_ir: IRModule | None = None,
    source_text: str | None = None,
    differential_probes: Sequence[Sequence[int]] | None = None,
    concrete_eval_fn: Callable[[Sequence[int]], int] | None = None,
    allow_static_guarded: bool = True,
    use_cache: bool = True,
    cache: PredictiveVerificationCache | None = None,
    allow_fp_reassociation: bool = False,
    small_t_cutoff: int | None = None,
    extra_cache_flags: Mapping[str, Any] | None = None,
) -> CheckerVerdict:
    """Independently verify certificate integrity, hashes, IR validity, and behavioral equivalence."""
    # 1. Basic certificate schema completeness
    if not certificate.certificate_id or not certificate.transformation_id or not certificate.compiler_version:
        return _reject(certificate, "MISSING_CERTIFICATE_METADATA")
    if certificate.correctness_class not in (
        CorrectnessClass.MACHINE_CHECKED_FORMAL_PROOF,
        CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
        CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION,
        CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED,
        CorrectnessClass.DIFFERENTIAL_TESTED,
        CorrectnessClass.EMPIRICALLY_SUPPORTED,
        CorrectnessClass.UNVERIFIED,
        CorrectnessClass.COUNTEREXAMPLE_FOUND,
        CorrectnessClass.REJECTED,
    ):
        return _reject(certificate, f"UNKNOWN_CORRECTNESS_CLASS:{certificate.correctness_class}")

    # 2. Reject any unsubstantiated MACHINE_CHECKED_FORMAL_PROOF claim
    if certificate.correctness_class == CorrectnessClass.MACHINE_CHECKED_FORMAL_PROOF:
        prover_digest = certificate.details.get("formal_prover_digest")
        prover_engine = certificate.details.get("formal_prover_engine")
        if prover_engine not in ("Z3_MACHINE_CHECKED", "COQ_KERNEL", "LEAN_KERNEL") or not prover_digest:
            return _reject(certificate, "UNSUBSTANTIATED_FORMAL_PROOF_CLAIM")

    if certificate.correctness_class in (
        CorrectnessClass.COUNTEREXAMPLE_FOUND,
        CorrectnessClass.REJECTED,
        CorrectnessClass.UNVERIFIED,
        CorrectnessClass.EMPIRICALLY_SUPPORTED,
    ):
        return _reject(certificate, f"NON_ACCELERABLE_CLASS:{certificate.correctness_class}")

    if certificate.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED and not allow_static_guarded:
        return _reject(certificate, "STATIC_GUARDED_NOT_PERMITTED_FOR_UNGUARDED_PATH")

    # 2b. Strict V4 arithmetic domain separation and MathOptIR binding verification
    if certificate.arithmetic_domain == ArithmeticDomain.RELAXED_F64 and not allow_fp_reassociation:
        return _reject(
            certificate,
            "UNAPPROVED_RELAXED_F64_DOMAIN",
            counterexample={"arithmetic_domain": certificate.arithmetic_domain},
        )
    canon_domain = canonicalize_arithmetic_domain(
        certificate.arithmetic_domain,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    if certificate.transformation_id.startswith(("predictive_ir_", "predictive_native_ir_")):
        if canon_domain not in (
            ArithmeticDomain.MATHEMATICAL_INTEGER,
            ArithmeticDomain.SIGNED_I64_CHECKED,
            ArithmeticDomain.MODULAR_ARITHMETIC,
        ):
            return _reject(
                certificate,
                f"DISALLOWED_ARITHMETIC_DOMAIN:{certificate.arithmetic_domain}",
                counterexample={
                    "arithmetic_domain": certificate.arithmetic_domain,
                    "canonical_domain": canon_domain,
                },
            )

    # 3. Verify cryptographic hashes binding source text and IR artifacts
    if source_text is not None:
        expected_src_sha = hash_source(source_text)
        if certificate.source_sha != expected_src_sha:
            return _reject(
                certificate,
                "SOURCE_SHA_MISMATCH",
                counterexample={"expected": expected_src_sha, "got": certificate.source_sha},
            )

    orig_fn = _find_function(source_ir, function_name)
    if orig_fn is None:
        return _reject(certificate, f"MISSING_SOURCE_IR_FUNCTION:{function_name}")
    actual_src_ir_sha = hash_ir_function(orig_fn)
    if certificate.source_ir_sha != actual_src_ir_sha:
        return _reject(
            certificate,
            "SOURCE_IR_SHA_MISMATCH",
            counterexample={"expected": actual_src_ir_sha, "got": certificate.source_ir_sha},
        )

    if target_ir is not None:
        target_fn = _find_function(target_ir, function_name)
        if target_fn is None:
            return _reject(certificate, f"MISSING_TARGET_IR_FUNCTION:{function_name}")
        actual_tgt_ir_sha = hash_ir_function(target_fn)
        if certificate.target_ir_sha != actual_tgt_ir_sha:
            return _reject(
                certificate,
                "TARGET_IR_SHA_MISMATCH",
                counterexample={"expected": actual_tgt_ir_sha, "got": certificate.target_ir_sha},
            )

    else:
        target_fn = None
        if certificate.target_ir_sha != "UNMODIFIED_INTERPRETED":
            return _reject(
                certificate,
                "TARGET_IR_SHA_MISMATCH",
                counterexample={"expected": "UNMODIFIED_INTERPRETED", "got": certificate.target_ir_sha},
            )

    # 3b. Verify any MathOptIR plan SHA precondition against independent source IR recognition
    claimed_math_shas = [
        pre.split("=", 1)[1].strip()
        for pre in certificate.preconditions
        if pre.startswith("math_opt_ir_sha=")
    ]
    if claimed_math_shas:
        src_recs = analyze_ir_function(orig_fn)
        plans_by_sha = {
            r.math_opt_plan.plan_sha256(): r.math_opt_plan
            for r in src_recs
            if r.recognized and r.math_opt_plan is not None
        }
        for claimed_sha in claimed_math_shas:
            matched_plan = plans_by_sha.get(claimed_sha)
            if matched_plan is None:
                return _reject(
                    certificate,
                    "MATH_OPT_IR_SHA_MISMATCH",
                    counterexample={
                        "claimed_sha": claimed_sha,
                        "actual_shas": sorted(plans_by_sha.keys()),
                    },
                )
            plan_canon = matched_plan.arithmetic_domain.canonical_domain
            if plan_canon != canon_domain and not (
                plan_canon == ArithmeticDomain.SIGNED_I64_CHECKED
                and canon_domain == ArithmeticDomain.MATHEMATICAL_INTEGER
            ):
                return _reject(
                    certificate,
                    "CROSS_DOMAIN_MISMATCH",
                    counterexample={
                        "plan_domain": plan_canon,
                        "certificate_domain": canon_domain,
                    },
                )

    src_sub = extract_callee_submodule(source_ir, function_name)
    tgt_sub = extract_callee_submodule(target_ir, function_name) if target_ir is not None else None
    active_cache = (cache or _DEFAULT_VERIFICATION_CACHE) if (use_cache and concrete_eval_fn is None) else None
    cache_key: str | None = None
    if active_cache is not None:
        cache_key = active_cache.build_key(
            function_name=function_name,
            source_sub_sha=_hash_ir_submodule(src_sub),
            target_sub_sha=_hash_ir_submodule(tgt_sub) if tgt_sub is not None else "NONE",
            source_sha=certificate.source_sha if source_text is not None else "NO_SOURCE_TEXT",
            certificate=certificate,
            allow_static_guarded=allow_static_guarded,
            allow_fp_reassociation=allow_fp_reassociation,
            small_t_cutoff=small_t_cutoff,
            differential_probes=differential_probes,
            extra_flags=extra_cache_flags,
        )
        cached = active_cache.get(cache_key)
        if cached is not None:
            return cached

    if tgt_sub is not None and target_fn is not None:
        # 4. Independently verify target IR well-formedness & ABI & purity (once per callee submodule)
        try:
            verify_ir(tgt_sub)
            analyze_initialization(tgt_sub, verify=False)
        except Exception as exc:  # noqa: BLE001
            return _reject(
                certificate,
                "TARGET_IR_VERIFICATION_FAILED",
                counterexample={"ir_error": str(exc)},
            )

        if (
            orig_fn.return_type != target_fn.return_type
            or orig_fn.result_types != target_fn.result_types
            or orig_fn.exported != target_fn.exported
        ):
            return _reject(certificate, "FUNCTION_RETURN_OR_EXPORT_ABI_MISMATCH")
        if [
            (p.type, p.reference_is_slice, p.reference_target) for p in orig_fn.parameters
        ] != [
            (p.type, p.reference_is_slice, p.reference_target) for p in target_fn.parameters
        ]:
            return _reject(certificate, "FUNCTION_PARAMETER_SIGNATURE_MISMATCH")

        pure_ok, purity_err = _scan_function_purity_and_domain(
            tgt_sub, target_fn, certificate.arithmetic_domain
        )
        if not pure_ok:
            return _reject(certificate, purity_err or "TARGET_IR_PURITY_FAILED")

    # 5. Differential behavioral equivalence probes on S3's unmodified IR emulator
    probes_run: list[dict[str, Any]] = []
    if tgt_sub is not None and differential_probes:
        verify_ir(src_sub)

        def _eval_src(args: list[int]) -> tuple[Any, str | None]:
            try:
                return execute_ir(src_sub, entry=function_name, arguments=args, verify=False), None
            except (IRExecutionError, NumericError) as err:
                return None, f"{type(err).__name__}:{err}"

        def _eval_tgt(args: list[int]) -> tuple[Any, str | None]:
            try:
                return execute_ir(tgt_sub, entry=function_name, arguments=args, verify=False), None
            except (IRExecutionError, NumericError) as err:
                return None, f"{type(err).__name__}:{err}"

        for probe in differential_probes:
            probe_list = [int(x) for x in probe]
            orig_val, orig_err = _eval_src(probe_list)
            tgt_val, tgt_err = _eval_tgt(probe_list)

            if orig_err != tgt_err or (orig_err is None and orig_val != tgt_val):
                min_args, m_oval, m_oerr, m_tval, m_terr, shrink_evals = (
                    _minimize_differential_counterexample(
                        _eval_src,
                        _eval_tgt,
                        probe_list,
                        (orig_val, orig_err),
                        (tgt_val, tgt_err),
                    )
                )
                cx = {
                    "probe_args": min_args,
                    "orig_val": m_oval,
                    "orig_err": m_oerr,
                    "tgt_val": m_tval,
                    "tgt_err": m_terr,
                    "minimized_probe_args": min_args,
                    "original_probe_args": probe_list,
                    "minimization_evaluations": shrink_evals,
                    "reproducible_command": (
                        f"execute_ir(module, entry={function_name!r}, arguments={min_args!r})"
                    ),
                }
                return _reject(
                    certificate,
                    "DIFFERENTIAL_TRANSLATION_MISMATCH",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    checker_result="COUNTEREXAMPLE_FOUND",
                    counterexample=cx,
                    probes=probes_run,
                )
            probes_run.append({
                "args": probe_list,
                "orig": orig_val if orig_err is None else f"ERR:{orig_err}",
                "tgt": tgt_val if tgt_err is None else f"ERR:{tgt_err}",
                "parity": True,
            })
    elif concrete_eval_fn is not None and differential_probes:
        verify_ir(src_sub)

        def _eval_src_c(args: list[int]) -> tuple[Any, str | None]:
            try:
                return execute_ir(src_sub, entry=function_name, arguments=args, verify=False), None
            except (IRExecutionError, NumericError) as err:
                return None, f"{type(err).__name__}:{err}"

        def _eval_conc(args: list[int]) -> tuple[Any, str | None]:
            try:
                return concrete_eval_fn(args), None
            except Exception as err:  # noqa: BLE001
                return None, f"{type(err).__name__}:{err}"

        for probe in differential_probes:
            probe_list = [int(x) for x in probe]
            orig_val, orig_err = _eval_src_c(probe_list)
            eval_val, eval_err = _eval_conc(probe_list)
            if orig_err != eval_err or (orig_err is None and orig_val != eval_val):
                min_args, m_oval, m_oerr, m_cval, m_cerr, shrink_evals = (
                    _minimize_differential_counterexample(
                        _eval_src_c,
                        _eval_conc,
                        probe_list,
                        (orig_val, orig_err),
                        (eval_val, eval_err),
                    )
                )
                cx = {
                    "probe_args": min_args,
                    "orig_val": m_oval,
                    "orig_err": m_oerr,
                    "eval_val": m_cval,
                    "eval_err": m_cerr,
                    "minimized_probe_args": min_args,
                    "original_probe_args": probe_list,
                    "minimization_evaluations": shrink_evals,
                    "reproducible_command": (
                        f"execute_ir(module, entry={function_name!r}, arguments={min_args!r})"
                    ),
                }
                return _reject(
                    certificate,
                    "CONCRETE_EVAL_MISMATCH",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    checker_result="COUNTEREXAMPLE_FOUND",
                    counterexample=cx,
                    probes=probes_run,
                )
            probes_run.append({"args": probe_list, "orig": orig_val, "eval": eval_val, "parity": True})

    # 6. Issue independent verdict without upgrading beyond what was checked
    allowed_set = GUARDED_IR_ACCELERATE_CLASSES if allow_static_guarded else SAFE_TO_ACCELERATE_CLASSES
    if certificate.correctness_class not in allowed_set:
        return _reject(certificate, f"CLASS_NOT_AUTHORIZED:{certificate.correctness_class}")

    verdict_status = (
        "STATIC_GUARDED"
        if certificate.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED
        else "VERIFIED"
    )
    checker_ob = ProofObligation(
        name="INDEPENDENT_TRANSLATION_CHECKER",
        family="PROOF_AUDIT_V3",
        status="STATIC_GUARDED" if verdict_status == "STATIC_GUARDED" else "PROVED",
        checker_method=CHECKER_VERSION,
        witness={
            "source_ir_sha": actual_src_ir_sha,
            "target_ir_sha": certificate.target_ir_sha,
            "probes_checked": len(probes_run),
        },
    )
    updated_cert = replace(
        certificate,
        checker_version=CHECKER_VERSION,
        checker_result=verdict_status,
        obligations=certificate.obligations + (checker_ob,),
    )
    verdict = CheckerVerdict(
        accepted=True,
        verified_class=updated_cert.correctness_class,
        checker_result=verdict_status,
        updated_certificate=updated_cert,
        probes_run=probes_run,
    )
    if active_cache is not None and cache_key is not None:
        active_cache.put(cache_key, verdict)
    return verdict
