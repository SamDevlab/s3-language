"""S3 V12 core: verified IR candidate registry, beyond GF(2).

The registry only advertises candidates AFTER running real independent
source-IR structural checkers. A candidate is never promoted from a label,
sampled test, arbitrary user-supplied proof or a benchmark value alone.

Families currently supported:
- BASELINE: unchanged original S3 IR (universally semantics-preserving);
- CHECKED_I64_PROGRESSION: monotone +constant/-constant, exact overflow
  guards, sourced from S3 IR (not GF2);
- GF2_GENERIC / GF2_CYCLIC: restricted proven bitvector operators.

A measured cost model chooses only among re-verified, correctly paired
measurements with material improvement. Otherwise uses baseline.
This is NOT wired into the production compiler and emits no code itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Mapping

from labs.predictive.gf2_ir_certificate import (
    GF2IRCertificate, GF2CertificationError, certify_gf2_ir,
    verify_gf2_certificate,
)
from labs.predictive.gf2_algorithm_selection import (
    circulant_polynomial_from_columns,
)
from labs.predictive.verified_i64_progression import (
    I64ProgressionCertificate, I64ProgressionProofError,
    certify_i64_progression_ir, verify_i64_progression_certificate,
)
from bootstrap.s3.ir import IRModule
from bootstrap.s3.predictive_verifier import hash_ir_function
from bootstrap.s3.verifier import verify_ir


class StrategyRegistryError(ValueError):
    pass


@dataclass(frozen=True)
class VerifiedStrategyCandidate:
    name: str
    family: str
    source_ir_sha256: str
    proof_kind: str
    proof_id: str
    proof_object: object | None
    property_description: str
    requires_guarded_inputs: bool = True
    automatic_production_pass: bool = False


@dataclass(frozen=True)
class StrategyCostObservation:
    source_ir_sha256: str
    candidate: str
    time_samples_us: tuple[float,...]
    cold_build_ms: float
    proof_ms: float
    result_parity: bool
    same_host: bool
    same_workload: bool
    measurement_method: str = "ALTERNATING_NATIVE_MEDIAN_WITH_SEPARATE_PROOF_COST"

    def validate(self, candidate:VerifiedStrategyCandidate)->None:
        if candidate.name!=self.candidate or candidate.source_ir_sha256!=self.source_ir_sha256:
            raise StrategyRegistryError("MISMATCHED_PROVENANCE")
        if not (self.result_parity and self.same_host and self.same_workload):
            raise StrategyRegistryError("INCOMPLETE_CORRECTNESS_OR_BENCHMARK_MATCH")
        if self.measurement_method!="ALTERNATING_NATIVE_MEDIAN_WITH_SEPARATE_PROOF_COST":
            raise StrategyRegistryError("UNTRUSTED_MEASUREMENT_METHOD")
        if len(self.time_samples_us)<7 or len(self.time_samples_us)%2==0:
            raise StrategyRegistryError("INSUFFICIENT_NATIVE_SAMPLES")
        vals=(*self.time_samples_us,self.cold_build_ms,self.proof_ms)
        if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in vals):
            raise StrategyRegistryError("INVALID_COST_VALUES")
        if median(self.time_samples_us)<=0:
            raise StrategyRegistryError("ZERO_RUNTIME_MEASUREMENT")


@dataclass(frozen=True)
class StrategySelectionDecision:
    selected: str
    baseline_total_us: float | None
    selected_total_us: float | None
    expected_calls: int
    reason: str
    rejected: tuple[str,...]
    production_compiler_changed: bool = False


def _function(module:IRModule,name:str):
    funcs=[f for f in module.functions if f.name==name]
    if len(funcs)!=1:
        raise StrategyRegistryError("FUNCTION_NOT_UNIQUE")
    return funcs[0]


def discover_verified_candidates(
    module:IRModule,
    function:str,
    *,
    gf2_width:int|None=None,
)->tuple[VerifiedStrategyCandidate,...]:
    """All entries derived from actual S3 IR; absence of proof = absence of candidate."""
    verify_ir(module)
    original=_function(module,function)
    original_hash=hash_ir_function(original)
    options=[VerifiedStrategyCandidate(
        name="BASELINE_S3_IR",
        family="ORIGINAL_IR",
        source_ir_sha256=original_hash,
        proof_kind="BYTE_FOR_BYTE_SOURCE_IR_IDENTITY",
        proof_id=original_hash,
        proof_object=None,
        property_description="Execute the exact original verified IR; no replacement",
        requires_guarded_inputs=False,
    )]

    try:
        progression=certify_i64_progression_ir(module,function)
        if verify_i64_progression_certificate(module,progression):
            options.append(VerifiedStrategyCandidate(
                name="I64_CHECKED_PROGRESSION",
                family="CHECKED_SIGNED_I64",
                source_ir_sha256=original_hash,
                proof_kind="MONOTONIC_I64_ADDITION_FROM_IR",
                proof_id=progression.certificate_sha256,
                proof_object=progression,
                property_description=f"Each original update adds {progression.delta}; guards preserve checked overflow",
            ))
    except I64ProgressionProofError:
        pass

    if gf2_width is not None:
        try:
            cert=certify_gf2_ir(module,function,gf2_width)
            if verify_gf2_certificate(module,cert):
                options.append(VerifiedStrategyCandidate(
                    name="GF2_GENERIC_MATRIX",
                    family="GF2_BITVECTOR",
                    source_ir_sha256=original_hash,
                    proof_kind="GF2_STRUCTURAL_IR_LINEARITY",
                    proof_id=cert.certificate_sha256,
                    proof_object=cert,
                    property_description="Certified GF(2) matrix binary powering",
                ))
                poly=circulant_polynomial_from_columns(cert.columns,gf2_width)
                if poly is not None:
                    options.append(VerifiedStrategyCandidate(
                        name="GF2_CYCLIC_POLYNOMIAL",
                        family="GF2_BITVECTOR",
                        source_ir_sha256=original_hash,
                        proof_kind="GF2_STRUCTURAL_IR_AND_EXACT_CIRCULANT",
                        proof_id=cert.certificate_sha256,
                        proof_object=cert,
                        property_description="Certified GF(2) cyclic convolution polynomial powering",
                    ))
        except GF2CertificationError:
            pass
    return tuple(options)


def _still_proved(module:IRModule, candidate:VerifiedStrategyCandidate,function:str)->bool:
    try:
        fn=_function(module,function)
        if hash_ir_function(fn)!=candidate.source_ir_sha256:
            return False
        if candidate.name=="BASELINE_S3_IR":
            return candidate.proof_id==candidate.source_ir_sha256 and candidate.proof_object is None
        if candidate.name=="I64_CHECKED_PROGRESSION":
            return (isinstance(candidate.proof_object,I64ProgressionCertificate)
                    and verify_i64_progression_certificate(module,candidate.proof_object))
        if candidate.name in ("GF2_GENERIC_MATRIX","GF2_CYCLIC_POLYNOMIAL"):
            c=candidate.proof_object
            if not isinstance(c,GF2IRCertificate) or not verify_gf2_certificate(module,c):
                return False
            if candidate.name=="GF2_CYCLIC_POLYNOMIAL":
                return circulant_polynomial_from_columns(c.columns,c.width) is not None
            return True
    except (ValueError,StrategyRegistryError):
        return False
    return False


def select_verified_strategy(
    module:IRModule,
    function:str,
    candidates:tuple[VerifiedStrategyCandidate,...],
    costs:Mapping[str,StrategyCostObservation],
    *,
    expected_calls:int,
    min_speedup:float=1.15,
)->StrategySelectionDecision:
    """Opt-in, fail-closed selection: cold+proof+warm amortized cost.

    No measurement => no promotion. Model only ranks observed costs; it
    never asserts empirical performance outside the observed calibration.
    """
    if type(expected_calls) is not int or expected_calls<1:
        raise StrategyRegistryError("INVALID_EXPECTED_CALLS")
    if type(min_speedup) not in (int,float) or not math.isfinite(min_speedup) or min_speedup<1.0:
        raise StrategyRegistryError("INVALID_MIN_SPEEDUP")
    if not candidates or len({x.name for x in candidates})!=len(candidates):
        raise StrategyRegistryError("INVALID_CANDIDATE_REGISTRY")
    original=discover_verified_candidates(module,function)
    base=next(c for c in original if c.name=="BASELINE_S3_IR")
    named={x.name:x for x in candidates}
    if named.get(base.name)!=base:
        raise StrategyRegistryError("SOURCE_IDENTITY_BASELINE_MISMATCH")
    for item in candidates:
        if not _still_proved(module,item,function):
            raise StrategyRegistryError("CERTIFICATE_OR_SOURCE_IR_INVALID")
        if item not in discover_verified_candidates(
            module,function,
            gf2_width=item.proof_object.width if isinstance(item.proof_object,GF2IRCertificate) else None
        ):
            raise StrategyRegistryError("CANDIDATE_NOT_FROM_CURRENT_REGISTRY")

    rejected=[]
    def total(c):
        obs=costs.get(c.name)
        if obs is None:
            rejected.append(c.name+":MISSING_COST")
            return None
        try:
            obs.validate(c)
        except StrategyRegistryError as exc:
            rejected.append(c.name+":"+str(exc))
            return None
        return (obs.cold_build_ms+obs.proof_ms)*1000+median(obs.time_samples_us)*expected_calls

    baseline_total=total(base)
    if baseline_total is None:
        return StrategySelectionDecision("BASELINE_S3_IR",None,None,expected_calls,
            "No valid measured baseline; fail closed",tuple(rejected))
    chosen=base
    best=baseline_total
    for candidate in candidates:
        if candidate==base:
            continue
        candidate_total=total(candidate)
        if candidate_total is not None and candidate_total*min_speedup<best:
            chosen,best=candidate,candidate_total
    return StrategySelectionDecision(
        selected=chosen.name,
        baseline_total_us=round(baseline_total,6),
        selected_total_us=round(best,6),
        expected_calls=expected_calls,
        reason=("Validated IR proof and matched amortized cost model" if chosen!=base
                else "No fully proven candidate exceeds the conservative cost margin"),
        rejected=tuple(rejected),
    )
