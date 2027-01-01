"""V10 experimental source-aware, FAIL-CLOSED GF(2) linearity certificate.

Proves a restricted *straight-line, pure, single-parameter* S3 IR function is
GF(2)-linear on 0 <= x < 2**width (1 <= width <= 32). It is a structural
bit-vector proof over exact S3 i64 bitwise builtin semantics, not BLR sampling.
No compiler flags or production optimizer paths are changed.

Unsupported branches, helper calls, external effects, dynamic shift/masks,
arithmetic, references and memory operations are REJECTED. This is an opt-in
checker, NOT a generally sound universal S3 IR theorem prover.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from bootstrap.s3.ir import IRFunction, IRModule, IROpcode, IRType
from bootstrap.s3.verifier import verify_ir

_U64 = (1 << 64) - 1
_VERSION = "s3-v10.1-gf2-ir-structural-proof"


class GF2CertificationError(ValueError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code + (": " + detail if detail else ""))


@dataclass(frozen=True)
class _LinearValue:
    """f(x)=constant XOR sum(column[i]*bit_i(x)) on 64-bit vectors."""
    constant: int
    columns: tuple[int, ...]

    def possible_support(self) -> int:
        out = self.constant
        for column in self.columns:
            out |= column
        return out & _U64

    def is_constant(self) -> bool:
        return all(c == 0 for c in self.columns)


@dataclass(frozen=True)
class GF2IRCertificate:
    function: str
    width: int
    ir_sha256: str
    columns: tuple[int, ...]
    certificate_sha256: str
    certification_method: str = _VERSION
    input_domain: str = "0 <= x < 2**width"
    semantic_basis: str = "S3 i64 bitwise operations as 64-bit two's-complement bitvectors"
    proof_scope: str = "SINGLE_BLOCK_PURE_IR_WITH_LOCAL_SCALAR_MEMORY"
    general_s3_program_proof: bool = False
    oracle_sampled: bool = False

    def to_dict(self) -> dict:
        return {
            "function": self.function,
            "width": self.width,
            "ir_sha256": self.ir_sha256,
            "columns": list(self.columns),
            "certificate_sha256": self.certificate_sha256,
            "certification_method": self.certification_method,
            "input_domain": self.input_domain,
            "semantic_basis": self.semantic_basis,
            "proof_scope": self.proof_scope,
            "general_s3_program_proof": self.general_s3_program_proof,
            "oracle_sampled": self.oracle_sampled,
            "status": "PROVED_FOR_RESTRICTED_PURE_IR_AND_DECLARED_INPUT_DOMAIN",
        }


def _fingerprint(fn: IRFunction) -> str:
    # Include every serialized opcode, operand, block and declared type.
    data = json.dumps(fn.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _cert_id(name: str, width: int, ir_hash: str, columns: tuple[int, ...]) -> str:
    blob = json.dumps({
        "version": _VERSION, "function": name,
        "width": width, "ir_sha256": ir_hash, "columns": list(columns),
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _xor(a: _LinearValue, b: _LinearValue) -> _LinearValue:
    return _LinearValue((a.constant ^ b.constant) & _U64,
                        tuple(x ^ y for x, y in zip(a.columns, b.columns, strict=True)))


def _mask(expr: _LinearValue, const: int) -> _LinearValue:
    return _LinearValue(expr.constant & const, tuple(x & const for x in expr.columns))


def _shift(expr: _LinearValue, count: int, left: bool) -> _LinearValue:
    if count < 0 or count >= 64:
        raise GF2CertificationError("SHIFT_OUT_OF_CERTIFIED_RANGE")
    if left:
        return _LinearValue((expr.constant << count) & _U64,
                            tuple((x << count) & _U64 for x in expr.columns))
    return _LinearValue(expr.constant >> count,
                        tuple(x >> count for x in expr.columns))


def _eval_pure_intrinsic(callee: str, params: list[_LinearValue]) -> _LinearValue:
    if callee == "i64_xor" and len(params) == 2:
        return _xor(*params)
    if callee == "i64_and" and len(params) == 2:
        a, b = params
        if a.is_constant():
            return _mask(b, a.constant)
        if b.is_constant():
            return _mask(a, b.constant)
        raise GF2CertificationError("STATE_DEPENDENT_AND_NOT_PROVED_LINEAR")
    if callee == "i64_or" and len(params) == 2:
        a, b = params
        if a.possible_support() & b.possible_support():
            raise GF2CertificationError("OVERLAPPING_OR_NOT_PROVED_LINEAR")
        # OR == XOR when support sets are disjoint for every input.
        return _xor(a, b)
    if callee in ("i64_shl", "i64_shr") and len(params) == 2:
        value, amount = params
        if not amount.is_constant():
            raise GF2CertificationError("DYNAMIC_SHIFT_NOT_CERTIFIED")
        # Interpret shift as S3 signed i64, not Python unbounded integer.
        count = amount.constant if amount.constant < (1 << 63) else amount.constant - (1 << 64)
        return _shift(value, count, left=(callee == "i64_shl"))
    raise GF2CertificationError("UNSUPPORTED_CALL", callee or "(unnamed)")


def certify_gf2_ir(module: IRModule, function: str, width: int) -> GF2IRCertificate:
    """Certify by exact algebra of each accepted S3 IR instruction.

    This proves linearity of the *declared restricted IR semantics* for every
    x in the width-bit input domain, not by sampling and not for unsupported
    branches. Does not activate any transform or change the original IR.
    """
    if type(width) is not int or not 1 <= width <= 32:
        raise GF2CertificationError("UNSUPPORTED_WIDTH", "expected integer 1..32")
    try:
        verify_ir(module)
    except Exception as exc:
        raise GF2CertificationError("INVALID_IR", str(exc)[:180]) from exc
    matches = [f for f in module.functions if f.name == function]
    if len(matches) != 1:
        raise GF2CertificationError("FUNCTION_NOT_UNIQUE_OR_MISSING")
    fn = matches[0]
    if fn.external or len(fn.blocks) != 1:
        raise GF2CertificationError("EFFECTS_MEMORY_OR_CONTROL_FLOW_UNSUPPORTED")
    # S3 uses private 1-element IR memory objects for source `mut` locals.
    # They are safe to track exactly only when they cannot escape via refs.
    mem_defs = {obj.index: obj for obj in fn.memory_objects}
    if any(obj.element_type is not IRType.I64 or obj.length != 1 or not obj.mutable
           for obj in fn.memory_objects):
        raise GF2CertificationError("NONSCALAR_OR_IMMUTABLE_MEMORY_UNSUPPORTED")
    if len(fn.parameters) != 1 or fn.parameters[0].type is not IRType.I64:
        raise GF2CertificationError("REQUIRES_SINGLE_I64_STATE_PARAMETER")
    p = fn.parameters[0]
    if p.reference_target is not None or p.reference_is_slice or p.reference_aggregate is not None:
        raise GF2CertificationError("REFERENCE_PARAMETER_UNSUPPORTED")
    if fn.return_type is not IRType.I64 or fn.result_types != (IRType.I64,):
        raise GF2CertificationError("REQUIRES_SINGLE_I64_RETURN")
    types = {r.index: r.type for r in fn.registers}
    mask = (1 << width) - 1
    env = {p.register: _LinearValue(0, tuple(1 << i for i in range(width)))}
    memory_values: dict[int, _LinearValue] = {}
    instructions = fn.blocks[0].instructions
    if not instructions or instructions[-1].opcode is not IROpcode.RETURN:
        raise GF2CertificationError("REQUIRES_SINGLE_TERMINAL_RETURN")
    for j, ins in enumerate(instructions):
        op = ins.opcode
        if op is IROpcode.RETURN:
            if j != len(instructions) - 1 or len(ins.operands) != 1 or ins.results:
                raise GF2CertificationError("UNSUPPORTED_RETURN")
            value = env.get(ins.operands[0])
            if value is None:
                raise GF2CertificationError("UNINITIALIZED_RETURN_REGISTER")
            if value.constant != 0:
                raise GF2CertificationError("AFFINE_NOT_LINEAR", "f(0)!=0")
            if value.possible_support() & ~mask:
                raise GF2CertificationError("OUTPUT_EXCEEDS_DECLARED_WIDTH")
            cols = value.columns
            h = _fingerprint(fn)
            return GF2IRCertificate(fn.name, width, h, cols,
                                    _cert_id(fn.name, width, h, cols))
        if op is IROpcode.STORE:
            if (ins.memory not in mem_defs or ins.results or len(ins.operands) != 2
                    or any(r not in env for r in ins.operands)
                    or types.get(ins.operands[0]) not in (IRType.TRYTE, IRType.I64)
                    or types.get(ins.operands[1]) is not IRType.I64):
                raise GF2CertificationError("UNSUPPORTED_LOCAL_STORE")
            index, value = (env[r] for r in ins.operands)
            if not index.is_constant() or index.constant != 0:
                raise GF2CertificationError("DYNAMIC_MEMORY_INDEX_UNSUPPORTED")
            memory_values[ins.memory] = value
            continue
        if ins.result is None or len(ins.results) != 1:
            raise GF2CertificationError("UNSUPPORTED_REGISTER_DEFINITION")
        result_type = types.get(ins.result)
        if op is IROpcode.CONST:
            if ins.operands or type(ins.immediate) is not int:
                raise GF2CertificationError("UNSUPPORTED_CONSTANT")
            if result_type is IRType.I64 and -(1<<63) <= ins.immediate < (1<<63):
                val = _LinearValue(ins.immediate & _U64, (0,)*width)
            elif result_type is IRType.TRYTE and ins.immediate == 0:
                # S3 lowers local scalar memory indices as a tryte zero.
                val = _LinearValue(0, (0,)*width)
            else:
                raise GF2CertificationError("UNSUPPORTED_CONSTANT_TYPE")
        elif result_type is not IRType.I64:
            raise GF2CertificationError("NON_I64_RESULT_UNSUPPORTED")
        elif op is IROpcode.MOVE:
            if len(ins.operands) != 1 or ins.operands[0] not in env:
                raise GF2CertificationError("UNSUPPORTED_MOVE")
            val = env[ins.operands[0]]
        elif op is IROpcode.LOAD:
            if (ins.memory not in mem_defs or len(ins.operands) != 1
                    or ins.operands[0] not in env
                    or types.get(ins.operands[0]) not in (IRType.TRYTE, IRType.I64)):
                raise GF2CertificationError("UNSUPPORTED_LOCAL_LOAD")
            index = env[ins.operands[0]]
            if not index.is_constant() or index.constant != 0:
                raise GF2CertificationError("DYNAMIC_MEMORY_INDEX_UNSUPPORTED")
            if ins.memory not in memory_values:
                raise GF2CertificationError("UNINITIALIZED_LOCAL_LOAD")
            val = memory_values[ins.memory]
        elif op is IROpcode.CALL:
            if any(types.get(r) is not IRType.I64 for r in ins.operands):
                raise GF2CertificationError("NON_I64_CALL_OPERAND")
            if any(r not in env for r in ins.operands):
                raise GF2CertificationError("UNINITIALIZED_CALL_OPERAND")
            val = _eval_pure_intrinsic(ins.callee or "",
                                       [env[r] for r in ins.operands])
        else:
            # In particular: branch, arithmetic, memory, external calls and
            # runtime guard side effects cannot silently enter a proof.
            raise GF2CertificationError("UNSUPPORTED_IR_OPCODE", str(op))
        env[ins.result] = val
    raise GF2CertificationError("UNREACHABLE_MISSING_RETURN")


def verify_gf2_certificate(module: IRModule, cert: GF2IRCertificate) -> bool:
    """Re-derive certificate from supplied IR; NEVER trust a stored JSON label."""
    if not isinstance(cert, GF2IRCertificate):
        return False
    try:
        expected = certify_gf2_ir(module, cert.function, cert.width)
    except GF2CertificationError:
        return False
    return cert == expected



def _apply_matrix(columns: tuple[int, ...], state: int) -> int:
    """Apply a GF(2) matrix represented by its source-bit columns."""
    result = 0
    while state:
        low = state & -state
        result ^= columns[low.bit_length() - 1]
        state ^= low
    return result


def certified_gf2_fast_forward(
    module: IRModule,
    cert: GF2IRCertificate,
    state: int,
    generations: int,
) -> int:
    """Compute f**generations(state) only after re-verifying source IR proof.

    Experimental Python helper; NOT an enabled compiler pass. The proof is
    structural for the restricted i64 bitvector IR, not for arbitrary S3 code.
    Exponential time in width is avoided; matrix powering is O(log N)
    composition rounds for a *fixed width* and pre-certified transition.
    """
    if not verify_gf2_certificate(module, cert):
        raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
    if (type(state) is not int or state < 0 or state >= (1 << cert.width)
            or type(generations) is not int or generations < 0 or generations > (1 << 63) - 1):
        raise GF2CertificationError("INPUT_OUTSIDE_CERTIFIED_DOMAIN")
    power = cert.columns
    result = state
    n = generations
    while n:
        if n & 1:
            result = _apply_matrix(power, result)
        n >>= 1
        if n:
            power = tuple(_apply_matrix(power, column) for column in power)
    return result
