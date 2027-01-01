"""S3 V12 proof-carrying candidate registry (opt-in, compiler-adjacent).

Two independent proof families:
* Existing source/IR-certified GF(2) cyclic-polynomial strategy.
* Exact signed-i64 identity from a deliberately restricted pure IR grammar:
  x, x+0, x*1, x/1, and moves of already proven identities.

No sampling can create a proof. Unsupported IR/effects/overflow cases are
rejected rather than optimized. This does NOT modify compiler defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal

from labs.predictive.gf2_ir_certificate import GF2IRCertificate, verify_gf2_certificate
from labs.predictive.gf2_algorithm_selection import select_certified_gf2_algorithm
from bootstrap.s3.ir import IRModule, IRFunction, IROpcode, IRType
from bootstrap.s3.verifier import verify_ir


class CandidateProofError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class VerifiedCandidate:
    family: str
    strategy: str
    source_function: str
    source_ir_sha256: str
    proof_sha256: str
    proof_scope: str
    estimated_primitive_ops: int
    generated_s3_source: str | None
    selected_by_default: bool = False
    proven_machine_code: bool = False

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _ir_hash(fn: IRFunction) -> str:
    blob = json.dumps(fn.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _identity_facts(module: IRModule, function: str) -> tuple[str, int] | None:
    """Induction on a single basic-block SSA IR; accepts no side effects.

    Addition by zero, multiplication by one and division by one are total
    on the complete signed i64 domain, including INT64_MIN. Any other
    instruction is rejected; this is not generalized algebraic rewriting.
    """
    try:
        verify_ir(module)
    except Exception as exc:
        raise CandidateProofError("INVALID_IR") from exc
    matches = [fn for fn in module.functions if fn.name == function]
    if len(matches) != 1:
        raise CandidateProofError("FUNCTION_NOT_UNIQUE")
    fn = matches[0]
    if (
        fn.external or fn.memory_objects or len(fn.blocks) != 1
        or len(fn.parameters) != 1 or fn.parameters[0].type is not IRType.I64
        or fn.parameters[0].reference_target is not None
        or fn.return_type is not IRType.I64
        or fn.result_types != (IRType.I64,)
        or fn.name == "main"
    ):
        return None
    instructions = fn.blocks[0].instructions
    if not instructions or instructions[-1].opcode is not IROpcode.RETURN:
        return None
    register_types = {r.index: r.type for r in fn.registers}
    facts: dict[int, tuple[str, int]] = {fn.parameters[0].register: ("input", 0)}
    for index, ins in enumerate(instructions):
        if ins.opcode is IROpcode.RETURN:
            if (index != len(instructions) - 1 or ins.results or
                    len(ins.operands) != 1 or
                    facts.get(ins.operands[0]) != ("input", 0)):
                return None
            return _ir_hash(fn), len(instructions)
        if (ins.result is None or len(ins.results) != 1 or
                register_types.get(ins.result) is not IRType.I64 or
                ins.result in facts):
            return None
        if ins.opcode is IROpcode.CONST:
            if (ins.operands or type(ins.immediate) is not int
                    or ins.immediate not in (0, 1)):
                return None
            facts[ins.result] = ("const", ins.immediate)
        elif ins.opcode is IROpcode.MOVE:
            if len(ins.operands) != 1 or ins.operands[0] not in facts:
                return None
            facts[ins.result] = facts[ins.operands[0]]
        elif ins.opcode in (IROpcode.ADD, IROpcode.MULTIPLY, IROpcode.DIVIDE):
            if len(ins.operands) != 2:
                return None
            left, right = (facts.get(reg) for reg in ins.operands)
            if ins.opcode is IROpcode.ADD:
                ok = ((left == ("input", 0) and right == ("const", 0))
                      or (right == ("input", 0) and left == ("const", 0)))
            elif ins.opcode is IROpcode.MULTIPLY:
                ok = ((left == ("input", 0) and right == ("const", 1))
                      or (right == ("input", 0) and left == ("const", 1)))
            else:
                ok = left == ("input", 0) and right == ("const", 1)
            if not ok:
                return None
            facts[ins.result] = ("input", 0)
        else:
            return None
    return None


def register_verified_candidates(
    module: IRModule,
    function: str,
    *,
    enable_experimental: bool = False,
    gf2_certificate: GF2IRCertificate | None = None,
) -> tuple[VerifiedCandidate, ...]:
    if enable_experimental is not True:
        raise CandidateProofError("EXPERIMENTAL_OPT_IN_REQUIRED")
    try:
        verify_ir(module)
    except Exception as exc:
        raise CandidateProofError("INVALID_IR") from exc
    matches = [fn for fn in module.functions if fn.name == function]
    if len(matches) != 1:
        raise CandidateProofError("FUNCTION_NOT_UNIQUE")
    fn = matches[0]
    fingerprint = _ir_hash(fn)
    original = VerifiedCandidate(
        "ORIGINAL_IR", "UNMODIFIED", fn.name, fingerprint,
        fingerprint, "SOURCE_IR_IDENTITY", len(fn.instructions), None,
    )
    candidates = [original]
    proof = _identity_facts(module, function)
    if proof is not None:
        proof_hash, instructions = proof
        body = (f"export fn {fn.name}(x: i64) -> i64:\n"
                "    return x\n\n"
                "export fn main() -> i64:\n    return 0\n")
        candidates.append(VerifiedCandidate(
            "I64_EXACT", "I64_PURE_IDENTITY", fn.name, fingerprint,
            proof_hash, "ALL_SIGNED_I64_INPUTS_PURE_STRAIGHT_LINE_IR",
            1, body,
        ))
    if gf2_certificate is not None:
        if gf2_certificate.function != function or not verify_gf2_certificate(module, gf2_certificate):
            raise CandidateProofError("GF2_CERTIFICATE_BINDING_INVALID")
        selection = select_certified_gf2_algorithm(module, gf2_certificate, requested="auto")
        if selection.selected == "GF2_CYCLIC_POLYNOMIAL":
            candidates.append(VerifiedCandidate(
                "GF2_EXACT", "GF2_CYCLIC_POLYNOMIAL",
                fn.name, fingerprint, gf2_certificate.certificate_sha256,
                "RESTRICTED_GF2_IR_CERTIFICATE_WIDTH_1_TO_32",
                gf2_certificate.width, None,
            ))
    return tuple(candidates)


def select_verified_candidate(
    module: IRModule,
    function: str,
    *,
    enable_experimental: bool = False,
    gf2_certificate: GF2IRCertificate | None = None,
    cost_hint: Literal["static_ops", "preserve"] = "static_ops",
) -> VerifiedCandidate:
    candidates = register_verified_candidates(
        module, function, enable_experimental=enable_experimental,
        gf2_certificate=gf2_certificate,
    )
    if cost_hint not in ("static_ops", "preserve"):
        raise CandidateProofError("UNSUPPORTED_COST_POLICY")
    if cost_hint == "preserve":
        return candidates[0]
    # Static counts are only a local deterministic tie-breaker, not a
    # calibrated predictor for workloads/hardware. Prefer original on ties.
    return min(candidates, key=lambda c: c.estimated_primitive_ops)
