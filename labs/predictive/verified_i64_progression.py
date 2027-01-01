"""V12: source-aware proof for a narrow, non-GF(2) signed-i64 progression.

Proves pure S3 IR update(x) == x + delta for ALL i64 states for which
the original checked additions finish normally. Allows a straight-line
chain of same-sign constant additions, private 1-slot locals, and MOVE.
Same-sign restriction ensures if endpoint is in i64 range then EVERY
intermediate original checked addition is in range. Input cycles are
not recognized by sampling. This is an experimental opt-in proof gate.

This does not certify arbitrary affine recurrences (a*x+b with a!=1).
No frontend, optimizer or production code path is modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from bootstrap.s3.ir import IRModule, IROpcode, IRType
from bootstrap.s3.verifier import verify_ir

MIN_I64=-(1<<63)
MAX_I64=(1<<63)-1


class I64ProgressionProofError(ValueError):
    def __init__(self, code: str):
        self.code=code
        super().__init__(code)


@dataclass(frozen=True)
class I64ProgressionCertificate:
    function: str
    ir_sha256: str
    delta: int
    certificate_sha256: str
    method: str = "S3_V12_I64_SAME_SIGN_ADDITION_STRUCTURAL_PROOF"
    domain: str = "SIGNED_I64_CHECKED_ADDITION"
    checker_trust_boundary: str = "RESTRICTED_IR_INDUCTION"
    statistically_inferred: bool = False
    universally_total: bool = False


@dataclass(frozen=True)
class _Expr:
    coefficient: int
    offset: int
    dependencies: frozenset[int]


def _hash(fn) -> str:
    return sha256(json.dumps(fn.to_dict(),sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _id(function:str,ir_sha:str,delta:int)->str:
    blob=json.dumps({"v":"V12_PROGRESSION_V1","name":function,"ir":ir_sha,"delta":delta},
                    sort_keys=True,separators=(",",":"))
    return sha256(blob.encode()).hexdigest()


def _is_i64(n):
    return type(n) is int and MIN_I64 <= n <= MAX_I64


def certify_i64_progression_ir(module:IRModule,function:str)->I64ProgressionCertificate:
    try:
        verify_ir(module)
    except Exception as exc:
        raise I64ProgressionProofError("INVALID_IR") from exc
    funcs=[f for f in module.functions if f.name==function]
    if len(funcs)!=1:
        raise I64ProgressionProofError("MISSING_OR_DUPLICATE_FUNCTION")
    fn=funcs[0]
    if fn.external or len(fn.blocks)!=1 or len(fn.parameters)!=1:
        raise I64ProgressionProofError("CONTROL_FLOW_OR_EXTERNAL_UNSUPPORTED")
    p=fn.parameters[0]
    if p.type is not IRType.I64 or p.reference_target is not None or p.reference_aggregate is not None:
        raise I64ProgressionProofError("PARAMETER_NOT_PURE_I64")
    if fn.return_type is not IRType.I64 or fn.result_types!=(IRType.I64,):
        raise I64ProgressionProofError("RETURN_NOT_I64")
    if any(m.element_type is not IRType.I64 or m.length!=1 or not m.mutable
           for m in fn.memory_objects):
        raise I64ProgressionProofError("NONSCALAR_MEMORY_UNSUPPORTED")
    memory={m.index for m in fn.memory_objects}
    types={r.index:r.type for r in fn.registers}
    env={p.register:_Expr(1,0,frozenset())}
    locals_:dict[int,_Expr]={}
    adds_seen:set[int]=set()
    shifts:list[int]=[]
    instructions=fn.blocks[0].instructions
    if not instructions or instructions[-1].opcode is not IROpcode.RETURN:
        raise I64ProgressionProofError("MISSING_TERMINAL_RETURN")
    for i,ins in enumerate(instructions):
        op=ins.opcode
        if op is IROpcode.RETURN:
            if i!=len(instructions)-1 or ins.results or len(ins.operands)!=1:
                raise I64ProgressionProofError("INVALID_RETURN")
            out=env.get(ins.operands[0])
            if out is None or types.get(ins.operands[0]) is not IRType.I64:
                raise I64ProgressionProofError("UNSUPPORTED_RETURN_VALUE")
            if out.coefficient!=1:
                raise I64ProgressionProofError("NOT_AN_ARITHMETIC_PROGRESSION")
            if not _is_i64(out.offset):
                raise I64ProgressionProofError("TOTAL_DELTA_OUT_OF_I64")
            if adds_seen != set(out.dependencies):
                # A dead checked add can trap independently of return.
                raise I64ProgressionProofError("DEAD_CHECKED_ADD")
            if any(s>0 for s in shifts) and any(s<0 for s in shifts):
                raise I64ProgressionProofError("MIXED_SIGN_GUARD_UNPROVED")
            h=_hash(fn)
            return I64ProgressionCertificate(function,h,out.offset,_id(function,h,out.offset))
        if op is IROpcode.STORE:
            if (ins.results or ins.memory not in memory or len(ins.operands)!=2
                    or any(r not in env for r in ins.operands)
                    or types.get(ins.operands[1]) is not IRType.I64):
                raise I64ProgressionProofError("UNSUPPORTED_STORE")
            idx,val=(env[x] for x in ins.operands)
            if idx.coefficient!=0 or idx.offset!=0:
                raise I64ProgressionProofError("DYNAMIC_MEMORY_INDEX")
            locals_[ins.memory]=val
            continue
        if len(ins.results)!=1 or ins.result is None:
            raise I64ProgressionProofError("UNSUPPORTED_IR_OPCODE")
        rt=types.get(ins.result)
        if op is IROpcode.CONST:
            if ins.operands or not _is_i64(ins.immediate):
                raise I64ProgressionProofError("UNSUPPORTED_CONSTANT")
            if rt not in (IRType.I64,IRType.TRYTE):
                raise I64ProgressionProofError("UNSUPPORTED_CONSTANT_TYPE")
            env[ins.result]=_Expr(0,ins.immediate,frozenset())
        elif op is IROpcode.MOVE:
            if rt is not IRType.I64 or len(ins.operands)!=1 or ins.operands[0] not in env:
                raise I64ProgressionProofError("UNSUPPORTED_MOVE")
            env[ins.result]=env[ins.operands[0]]
        elif op is IROpcode.LOAD:
            if (rt is not IRType.I64 or ins.memory not in locals_
                    or len(ins.operands)!=1 or ins.operands[0] not in env):
                raise I64ProgressionProofError("UNSUPPORTED_LOAD")
            idx=env[ins.operands[0]]
            if idx.coefficient!=0 or idx.offset!=0:
                raise I64ProgressionProofError("DYNAMIC_MEMORY_INDEX")
            env[ins.result]=locals_[ins.memory]
        elif op in (IROpcode.ADD, IROpcode.NUMERIC_DIFFERENCE):
            if (rt is not IRType.I64 or len(ins.operands)!=2
                    or any(types.get(x) is not IRType.I64 or x not in env for x in ins.operands)):
                raise I64ProgressionProofError("UNSUPPORTED_ADD")
            a,b=(env[x] for x in ins.operands)
            if a.coefficient+b.coefficient!=1:
                # Two variable operands or constant-only add are excluded,
                # since original checked traps could differ from shortcut.
                raise I64ProgressionProofError("NONLINEAR_OR_CONSTANT_ADD")
            if op is IROpcode.NUMERIC_DIFFERENCE:
                if a.coefficient!=1 or b.coefficient!=0:
                    raise I64ProgressionProofError("NEGATIVE_VARIABLE_UNSUPPORTED")
                base,const=a,b
                step=-const.offset
                if not _is_i64(step):
                    raise I64ProgressionProofError("SIGNED_NEGATION_OVERFLOW")
            else:
                base=a if a.coefficient==1 else b
                const=b if a.coefficient==1 else a
                step=const.offset
            if const.dependencies:
                raise I64ProgressionProofError("UNEXPECTED_CONST_DEPENDENCIES")
            if not _is_i64(base.offset+step):
                raise I64ProgressionProofError("INTERMEDIATE_DELTA_OUT_OF_I64")
            adds_seen.add(ins.result)
            shifts.append(step)
            env[ins.result]=_Expr(1,base.offset+step,
                                  base.dependencies | frozenset((ins.result,)))
        else:
            raise I64ProgressionProofError("UNSUPPORTED_IR_OPCODE")
    raise I64ProgressionProofError("MISSING_RETURN")


def verify_i64_progression_certificate(module:IRModule,cert:I64ProgressionCertificate)->bool:
    if not isinstance(cert,I64ProgressionCertificate):
        return False
    try:
        return cert==certify_i64_progression_ir(module,cert.function)
    except I64ProgressionProofError:
        return False


def calculate_checked_progression(
    module:IRModule,cert:I64ProgressionCertificate,state:int,steps:int,
)->int:
    """Exact closed form under the original i64 checked-add semantics.

    For monotone same-sign per-step addition, endpoint in signed-i64
    range implies every intermediate update has no checked overflow.
    """
    if not verify_i64_progression_certificate(module,cert):
        raise I64ProgressionProofError("CERTIFICATE_BINDING_INVALID")
    if not _is_i64(state) or type(steps) is not int or not 0<=steps<=MAX_I64:
        raise I64ProgressionProofError("INPUT_OUT_OF_DOMAIN")
    result=state+steps*cert.delta
    if not _is_i64(result):
        raise I64ProgressionProofError("CHECKED_I64_OVERFLOW")
    return result
