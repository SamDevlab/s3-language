"""V16: opt-in two-endpoint interval proof for signed-i64 S3 slice indices.

A TSLOAD with index base+k may omit its dynamic bounds comparison ONLY
after two earlier *checked* TSLOADs in the same straight-line basic block
used exactly the same slice pointer, length and element type, at offsets
lo and hi bracketing k (lo < k < hi), with 0 <= hi-lo <= 64.

Safety (signed 64-bit):
* i64 TADD itself still executes and retains overflow traps.
* A successful checked endpoint index has signed value in [0,len).
* S3 i64 addition checks overflow; those computations remain untouched.
  Successful endpoint checks establish 0 <= base+lo <= base+k <=
  base+hi < length using ordinary monotonic integer arithmetic.
  An overflowing endpoint or intermediary traps as before.
* Do not move any loads or arithmetic; the two endpoint checks occur
  before the eliminated check on every path through this basic block.
* No cross-block fact propagation, pointer/length write, call, store,
  reference operation, or unknown opcode can reuse the proof.
* Existing HP03 proven loads cannot serve as guard witnesses, and HP03
  versioned functions are skipped to prevent optimization interference.
* No numeric interval proof is synthesized from a branch predicate or
  from unverified source-name/function-name patterns.

The pass only marks a later TSLOAD.bounds_proven, leaving its actual
load, initialization checks and instruction-budget tracking in place.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ...assembly import AssemblyFunction, AssemblyType
from .liveness import instruction_use_def

_MAX_SPAN = 64

# Positive allowlist: a future opcode with unknown side effects MUST
# invalidate every interval witness, even if liveness knows its use/defs.
_SAFE_STRAIGHTLINE = frozenset({
    "TCONST", "TMOV", "TADD", "TLOAD", "TSLOAD", "TRET",
    "TJMP", "TBR3", "TINV", "TNDIFF", "TMUL", "TDIV",
    "TCMP", "TREL", "TMIN", "TMAX", "TCVT", "TSLEN",
})


@dataclass(frozen=True, slots=True)
class SliceIntervalWitnessV16:
    """Inspectable source-IR witness: two earlier actual checked loads."""

    block: str
    load_instruction: int
    lower_checked_instruction: int
    upper_checked_instruction: int
    lower_offset: int
    target_offset: int
    upper_offset: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "block": self.block,
            "load_instruction": self.load_instruction,
            "lower_checked_instruction": self.lower_checked_instruction,
            "upper_checked_instruction": self.upper_checked_instruction,
            "lower_offset": self.lower_offset,
            "target_offset": self.target_offset,
            "upper_offset": self.upper_offset,
        }


@dataclass(frozen=True, slots=True)
class SliceIntervalProofV16Stats:
    proven_interior_loads: int = 0
    checked_endpoint_loads: int = 0
    conservative_barriers: int = 0
    skipped_due_to_hp03: bool = False
    max_span: int = _MAX_SPAN
    proof_witnesses: tuple[SliceIntervalWitnessV16, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "proven_interior_loads": self.proven_interior_loads,
            "checked_endpoint_loads": self.checked_endpoint_loads,
            "conservative_barriers": self.conservative_barriers,
            "skipped_due_to_hp03": self.skipped_due_to_hp03,
            "max_span": self.max_span,
            "proof_witnesses": [x.to_dict() for x in self.proof_witnesses],
        }


def prove_slice_intervals_v16(
    function: AssemblyFunction,
) -> tuple[AssemblyFunction, SliceIntervalProofV16Stats]:
    if function.external or not function.blocks:
        return function, SliceIntervalProofV16Stats()

    # HP03's versioned fast path has an independent guard contract.
    if any(
        "__fast_" in block.label
        and any(ins.bounds_proven for ins in block.instructions)
        for block in function.blocks
    ):
        return function, SliceIntervalProofV16Stats(skipped_due_to_hp03=True)

    updated_blocks = []
    proof_records: list[SliceIntervalWitnessV16] = []
    proved = endpoint_count = barriers = 0
    reg_types = function.all_register_types
    for block in function.blocks:
        generations: dict[int, int] = {}
        identities: dict[int, tuple[object, ...]] = {}
        constants: dict[int, int] = {}
        affine: dict[int, tuple[tuple[object, ...], int]] = {}
        # key = slice identity, length identity, element type, base identity
        witnesses: dict[tuple[object, ...], dict[int, int]] = {}
        instructions = []
        for instruction_position, ins in enumerate(block.instructions):
            op = ins.opcode.name
            regs = ins.registers

            def token(register: int) -> tuple[object, ...]:
                return identities.get(
                    register,
                    ("register", register, generations.get(register, 0)),
                )

            def index_expr(register: int) -> tuple[tuple[object, ...], int]:
                # A direct register is the zero-offset anchor for this
                # register generation. No global value-range guessing.
                return affine.get(register, (token(register), 0))

            try:
                _, defs = instruction_use_def(ins)
            except (KeyError, IndexError, TypeError, ValueError):
                # Unknown uses/defs are not allowed to license proof.
                identities.clear()
                constants.clear()
                affine.clear()
                witnesses.clear()
                barriers += 1
                defs = frozenset(regs)

            if op not in _SAFE_STRAIGHTLINE:
                identities.clear()
                constants.clear()
                affine.clear()
                witnesses.clear()
                barriers += 1

            pending_identity = None
            pending_const = None
            pending_affine = None
            if op == "TMOV" and len(regs) == 2:
                pending_identity = token(regs[1])
                pending_const = constants.get(regs[1])
                pending_affine = affine.get(regs[1])
            elif op == "TCONST" and len(regs) == 1:
                if (
                    reg_types.get(regs[0]) is AssemblyType.I64
                    and type(ins.immediate) is int
                ):
                    pending_const = ins.immediate
            elif op == "TADD" and len(regs) == 3:
                dest, lhs, rhs = regs
                if (
                    reg_types.get(dest) is AssemblyType.I64
                    and reg_types.get(lhs) is AssemblyType.I64
                    and reg_types.get(rhs) is AssemblyType.I64
                ):
                    # Source proof is intentionally restricted to
                    # a single signed-I64 ADD by a small nonnegative
                    # compile-time constant, from an unmodified base.
                    if (
                        rhs in constants
                        and 0 <= constants[rhs] <= _MAX_SPAN
                        and lhs not in constants
                    ):
                        pending_affine = (token(lhs), constants[rhs])
                    elif (
                        lhs in constants
                        and 0 <= constants[lhs] <= _MAX_SPAN
                        and rhs not in constants
                    ):
                        pending_affine = (token(rhs), constants[lhs])

            if op == "TSLOAD" and len(regs) == 4:
                _, ref, length, index = regs
                if reg_types.get(index) is AssemblyType.I64:
                    anchor, offset = index_expr(index)
                    identity = (
                        token(ref), token(length),
                        ins.reference_target, anchor,
                    )
                    seen = witnesses.setdefault(identity, {})
                    if ins.bounds_proven:
                        # An unchecked / HP03-proven access is NEVER
                        # evidence of a dynamic checked endpoint.
                        pass
                    else:
                        pairing = next(
                            (
                                (lo, hi, seen[lo], seen[hi])
                                for lo in sorted(seen)
                                for hi in sorted(seen)
                                if lo < offset < hi
                                and 0 < hi - lo <= _MAX_SPAN
                            ),
                            None,
                        )
                        if pairing is not None:
                            lower, upper, lower_site, upper_site = pairing
                            # The verified predecessor sites are both
                            # earlier in the same straight-line block.
                            if (
                                lower_site < instruction_position
                                and upper_site < instruction_position
                            ):
                                ins = replace(ins, bounds_proven=True)
                                proved += 1
                                proof_records.append(
                                    SliceIntervalWitnessV16(
                                        block=block.label,
                                        load_instruction=instruction_position,
                                        lower_checked_instruction=lower_site,
                                        upper_checked_instruction=upper_site,
                                        lower_offset=lower,
                                        target_offset=offset,
                                        upper_offset=upper,
                                    )
                                )
                            else:
                                seen.setdefault(offset, instruction_position)
                                endpoint_count += 1
                        else:
                            seen.setdefault(offset, instruction_position)
                            endpoint_count += 1

            instructions.append(ins)

            for reg in defs:
                generations[reg] = generations.get(reg, 0) + 1
                identities.pop(reg, None)
                constants.pop(reg, None)
                affine.pop(reg, None)
            if len(defs) == 1:
                dest = next(iter(defs))
                if pending_identity is not None:
                    identities[dest] = pending_identity
                if pending_const is not None:
                    constants[dest] = pending_const
                if pending_affine is not None:
                    affine[dest] = pending_affine

        updated_blocks.append(replace(block, instructions=tuple(instructions)))

    return (
        replace(function, blocks=tuple(updated_blocks)) if proved else function,
        SliceIntervalProofV16Stats(
            proved, endpoint_count, barriers,
            proof_witnesses=tuple(proof_records),
        ),
    )
