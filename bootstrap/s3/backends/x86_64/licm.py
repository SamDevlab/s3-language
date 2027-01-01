"""Safe Loop-Invariant Code Motion (LICM) for the S3 x86_64 backend (V4.8)."""

from __future__ import annotations

from dataclasses import replace

from ...assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
)
from .loop_bounds import _const_ints_and_immutable_mems, _find_natural_loops

_SAFE_PURE_OPCODES = frozenset({
    AssemblyOpcode.TCONST,
    AssemblyOpcode.TMOV,
    AssemblyOpcode.TINV,
    AssemblyOpcode.TADD,
    AssemblyOpcode.TNDIFF,
    AssemblyOpcode.TMUL,
    AssemblyOpcode.TCVT,
    AssemblyOpcode.TMIN,
    AssemblyOpcode.TMAX,
})


def _written_regs(ins: AssemblyInstruction) -> tuple[int, ...]:
    if ins.opcode is AssemblyOpcode.TCALL:
        return ins.registers[: ins.result_width]
    if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE} or ins.is_terminator or not ins.registers:
        return ()
    return (ins.registers[0],)


def _read_regs(ins: AssemblyInstruction) -> tuple[int, ...]:
    if ins.opcode is AssemblyOpcode.TCALL:
        return ins.registers[ins.result_width :]
    if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE}:
        return ins.registers
    if ins.is_terminator or not ins.registers:
        return ins.registers
    return ins.registers[1:]


def _collect_loop_stats(
    blocks: list[AssemblyBlock],
    loop_blocks: set[str],
) -> tuple[set[int], dict[int, int]]:
    """Return distinct registers touched in a loop and per-register read counts."""
    touched: set[int] = set()
    read_counts: dict[int, int] = {}
    for block in blocks:
        if block.label not in loop_blocks:
            continue
        for ins in block.instructions:
            for r in _written_regs(ins):
                touched.add(r)
            for r in _read_regs(ins):
                touched.add(r)
                read_counts[r] = read_counts.get(r, 0) + 1
    return touched, read_counts


def _is_large_immediate(value: int | None) -> bool:
    return value is not None and not (-(1 << 31) <= value < (1 << 31))


def hoist_loop_invariants_in_function(
    function: AssemblyFunction,
    *,
    hoist_constants: bool = True,
    hoist_body_constants: bool = False,
    max_hoisted_constants_per_loop: int | None = None,
    max_loop_live_regs: int | None = None,
) -> tuple[AssemblyFunction, int]:
    """Hoist strictly safe pure loop-invariant instructions into single-entry preheaders.

    Returns (updated_function, hoisted_count).
    Never hoists memory loads/stores, calls, divisions, or multi-def registers.
    """
    loops = _find_natural_loops(function)
    if not loops:
        return function, 0

    preds: dict[str, list[str]] = {b.label: [] for b in function.blocks}
    for b in function.blocks:
        if not b.instructions:
            continue
        term = b.instructions[-1]
        targets = (
            term.labels[:1]
            if term.opcode is AssemblyOpcode.TJMP
            else (term.labels if term.opcode is AssemblyOpcode.TBR3 else ())
        )
        for t in targets:
            if t in preds:
                preds[t].append(b.label)

    # Global def counts to enforce SSA-like single-definition safety
    global_defs: dict[int, int] = {}
    for b in function.blocks:
        for ins in b.instructions:
            for r in _written_regs(ins):
                global_defs[r] = global_defs.get(r, 0) + 1

    cur_blocks = list(function.blocks)
    hoisted_total = 0

    for header_lbl, loop_blocks in loops:
        outside_preds = [p for p in preds.get(header_lbl, []) if p not in loop_blocks]
        if len(outside_preds) != 1:
            continue
        preheader_lbl = outside_preds[0]
        preheader_idx = next((i for i, b in enumerate(cur_blocks) if b.label == preheader_lbl), None)
        if preheader_idx is None:
            continue
        preheader = cur_blocks[preheader_idx]
        if not preheader.instructions or preheader.instructions[-1].opcode is not AssemblyOpcode.TJMP:
            continue

        _, written_in_loop, _ = _const_ints_and_immutable_mems(
            replace(function, blocks=tuple(cur_blocks)), loop_blocks
        )
        touched_regs, read_counts = _collect_loop_stats(cur_blocks, loop_blocks)
        const_budget: int | None = max_hoisted_constants_per_loop
        if hoist_constants and max_loop_live_regs is not None:
            headroom = max_loop_live_regs - len(touched_regs)
            if headroom <= 0:
                const_budget = 0
            elif const_budget is None:
                const_budget = headroom
            else:
                const_budget = min(const_budget, headroom)

        selected_const_ids: set[int] | None = None
        if hoist_constants and const_budget is not None:
            candidates: list[tuple[int, int, int]] = []
            for b in cur_blocks:
                if b.label != header_lbl and not (hoist_body_constants and b.label in loop_blocks):
                    continue
                for idx_in_blk, ins in enumerate(b.instructions):
                    if ins.opcode is not AssemblyOpcode.TCONST:
                        continue
                    w = _written_regs(ins)
                    if len(w) == 1 and global_defs.get(w[0], 0) == 1:
                        reg = w[0]
                        score = (
                            100 if _is_large_immediate(ins.immediate) else 0
                        ) + read_counts.get(reg, 0) * 10
                        # Negate order index so ties prefer header / earlier program order.
                        candidates.append((score, -len(candidates), id(ins)))
            candidates.sort(reverse=True)
            selected_const_ids = {
                cid for _, _, cid in candidates[: max(0, const_budget)]
            }

        # Hoist from header (guaranteed executed on every loop entry) and, when
        # explicitly enabled for research, pure single-def TCONSTs from loop blocks.
        hoisted_insns: list[AssemblyInstruction] = []
        hoisted_regs: set[int] = set()
        new_blocks: list[AssemblyBlock] = []
        hoisted_here = 0

        for b in cur_blocks:
            in_scope = b.label == header_lbl or (
                hoist_constants and hoist_body_constants and b.label in loop_blocks
            )
            if not in_scope:
                new_blocks.append(b)
                continue
            kept: list[AssemblyInstruction] = []
            for ins in b.instructions:
                if ins.opcode is AssemblyOpcode.TCONST:
                    if not hoist_constants:
                        kept.append(ins)
                        continue
                    if selected_const_ids is not None and id(ins) not in selected_const_ids:
                        kept.append(ins)
                        continue
                elif b.label != header_lbl:
                    kept.append(ins)
                    continue
                w = _written_regs(ins)
                if (
                    ins.opcode in _SAFE_PURE_OPCODES
                    and len(w) == 1
                    and global_defs.get(w[0], 0) == 1
                    and all((r not in written_in_loop or r in hoisted_regs) for r in _read_regs(ins))
                ):
                    hoisted_insns.append(ins)
                    hoisted_regs.add(w[0])
                    hoisted_here += 1
                else:
                    kept.append(ins)
            new_blocks.append(AssemblyBlock(b.label, tuple(kept)))

        if hoisted_insns:
            ph = new_blocks[preheader_idx]
            new_blocks[preheader_idx] = AssemblyBlock(
                ph.label,
                ph.instructions[:-1] + tuple(hoisted_insns) + (ph.instructions[-1],),
            )
            cur_blocks = new_blocks
            hoisted_total += hoisted_here

    if hoisted_total == 0:
        return function, 0
    return replace(function, blocks=tuple(cur_blocks)), hoisted_total


def hoist_pressure_bounded_constants(
    function: AssemblyFunction,
    *,
    max_hoisted_per_loop: int = 3,
    max_loop_live_regs: int = 24,
    include_loop_body: bool = True,
) -> tuple[AssemblyFunction, int]:
    """Hoist high-value single-def TCONSTs only when loop pressure and spills do not worsen."""
    from .allocation import analyze_allocation_diagnostics

    base_diag = analyze_allocation_diagnostics(function)
    for cap in (max_hoisted_per_loop, 1):
        if cap <= 0:
            break
        candidate, count = hoist_loop_invariants_in_function(
            function,
            hoist_constants=True,
            hoist_body_constants=include_loop_body,
            max_hoisted_constants_per_loop=cap,
            max_loop_live_regs=max_loop_live_regs,
        )
        if count == 0:
            return function, 0
        cand_diag = analyze_allocation_diagnostics(candidate)
        if (
            cand_diag.stack_resident_vregs <= base_diag.stack_resident_vregs
            and cand_diag.f64_spilled <= base_diag.f64_spilled
        ):
            return candidate, count
    return function, 0


_F64_PURE_BODY_OPCODES = frozenset({
    AssemblyOpcode.TCONST,
    AssemblyOpcode.TINV,
    AssemblyOpcode.TADD,
    AssemblyOpcode.TNDIFF,
    AssemblyOpcode.TMUL,
})


def hoist_f64_body_invariants(
    function: AssemblyFunction,
    *,
    max_hoisted_per_loop: int = 8,
) -> tuple[AssemblyFunction, int]:
    """Hoist pure, non-trapping F64 loop-invariant ops from loop bodies into preheaders.

    IEEE-754 scalar F64 instructions (``movabs+movq``, ``addsd``, ``subsd``, ``mulsd``,
    ``xorpd``) never trap in native x86-64. Hoisting is accepted only when register
    allocation diagnostics confirm zero additional spills.
    """
    loops = _find_natural_loops(function)
    if not loops:
        return function, 0

    from .allocation import analyze_allocation_diagnostics

    reg_types = function.all_register_types
    preds: dict[str, list[str]] = {b.label: [] for b in function.blocks}
    for b in function.blocks:
        if not b.instructions:
            continue
        term = b.instructions[-1]
        targets = (
            term.labels[:1]
            if term.opcode is AssemblyOpcode.TJMP
            else (term.labels if term.opcode is AssemblyOpcode.TBR3 else ())
        )
        for t in targets:
            if t in preds:
                preds[t].append(b.label)

    global_defs: dict[int, int] = {}
    for b in function.blocks:
        for ins in b.instructions:
            for r in _written_regs(ins):
                global_defs[r] = global_defs.get(r, 0) + 1

    base_diag = analyze_allocation_diagnostics(function)
    cur_blocks = list(function.blocks)
    hoisted_total = 0

    for header_lbl, loop_blocks in loops:
        outside_preds = [p for p in preds.get(header_lbl, []) if p not in loop_blocks]
        if len(outside_preds) != 1:
            continue
        preheader_lbl = outside_preds[0]
        preheader_idx = next((i for i, b in enumerate(cur_blocks) if b.label == preheader_lbl), None)
        if preheader_idx is None:
            continue
        preheader = cur_blocks[preheader_idx]
        if not preheader.instructions or preheader.instructions[-1].opcode is not AssemblyOpcode.TJMP:
            continue

        _, written_in_loop, _ = _const_ints_and_immutable_mems(
            replace(function, blocks=tuple(cur_blocks)), loop_blocks
        )
        hoisted_insns: list[AssemblyInstruction] = []
        hoisted_regs: set[int] = set()
        new_blocks: list[AssemblyBlock] = []
        # Deduplicate identical F64 constants within the same loop before hoisting
        const_alias: dict[int, int] = {}
        const_by_bits: dict[tuple[str, object], int] = {}

        for b in cur_blocks:
            if b.label not in loop_blocks:
                new_blocks.append(b)
                continue
            kept: list[AssemblyInstruction] = []
            for ins in b.instructions:
                if const_alias and ins.registers:
                    uses_idx = range(0, len(ins.registers)) if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE, AssemblyOpcode.TRET, AssemblyOpcode.TBR3} else (
                        range(ins.result_width, len(ins.registers)) if ins.opcode is AssemblyOpcode.TCALL else range(1, len(ins.registers))
                    )
                    regs_l = list(ins.registers)
                    rw_any = False
                    for u_i in uses_idx:
                        if regs_l[u_i] in const_alias:
                            regs_l[u_i] = const_alias[regs_l[u_i]]
                            rw_any = True
                    if rw_any:
                        ins = replace(ins, registers=tuple(regs_l))

                w = _written_regs(ins)
                if (
                    len(hoisted_insns) < max_hoisted_per_loop
                    and ins.opcode in _F64_PURE_BODY_OPCODES
                    and len(w) == 1
                    and reg_types.get(w[0]) is AssemblyType.F64
                    and global_defs.get(w[0], 0) == 1
                    and all((r not in written_in_loop or r in hoisted_regs) for r in _read_regs(ins))
                ):
                    if ins.opcode is AssemblyOpcode.TCONST:
                        import math
                        fval = float(ins.immediate)
                        key = ("f64", math.copysign(1.0, fval), fval)
                        existing = const_by_bits.get(key)
                        if existing is not None:
                            const_alias[w[0]] = existing
                            continue
                        const_by_bits[key] = w[0]
                    hoisted_insns.append(ins)
                    hoisted_regs.add(w[0])
                    continue
                kept.append(ins)
            new_blocks.append(AssemblyBlock(b.label, tuple(kept)))

        if not hoisted_insns and not const_alias:
            continue
        if const_alias:
            rewritten_blocks: list[AssemblyBlock] = []
            for b in new_blocks:
                new_ins: list[AssemblyInstruction] = []
                for ins in b.instructions:
                    if ins.registers:
                        uses_idx = range(0, len(ins.registers)) if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE, AssemblyOpcode.TRET, AssemblyOpcode.TBR3} else (
                            range(ins.result_width, len(ins.registers)) if ins.opcode is AssemblyOpcode.TCALL else range(1, len(ins.registers))
                        )
                        regs_l = list(ins.registers)
                        rw_any = False
                        for u_i in uses_idx:
                            if regs_l[u_i] in const_alias:
                                regs_l[u_i] = const_alias[regs_l[u_i]]
                                rw_any = True
                        if rw_any:
                            ins = replace(ins, registers=tuple(regs_l))
                    new_ins.append(ins)
                rewritten_blocks.append(AssemblyBlock(b.label, tuple(new_ins)))
            new_blocks = rewritten_blocks

        ph = new_blocks[preheader_idx]
        new_blocks[preheader_idx] = AssemblyBlock(
            ph.label,
            ph.instructions[:-1] + tuple(hoisted_insns) + (ph.instructions[-1],),
        )
        candidate = replace(function, blocks=tuple(new_blocks))
        cand_diag = analyze_allocation_diagnostics(candidate)
        if (
            cand_diag.stack_resident_vregs <= base_diag.stack_resident_vregs
            and cand_diag.f64_spilled <= base_diag.f64_spilled
        ):
            cur_blocks = new_blocks
            base_diag = cand_diag
            hoisted_total += len(hoisted_insns) + len(const_alias)

    if hoisted_total == 0:
        return function, 0
    return replace(function, blocks=tuple(cur_blocks)), hoisted_total


def hoist_loop_invariants(program: AssemblyProgram) -> tuple[AssemblyProgram, int]:
    updated_fns: list[AssemblyFunction] = []
    total = 0
    for fn in program.functions:
        ufn, cnt = hoist_loop_invariants_in_function(fn)
        updated_fns.append(ufn)
        total += cnt
    if total == 0:
        return program, 0
    return replace(program, functions=tuple(updated_fns)), total
