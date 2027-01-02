"""Deterministic physical register allocator for S3 Assembly."""

from __future__ import annotations

from dataclasses import dataclass
from ...assembly import AssemblyFunction, AssemblyOpcode, AssemblyType
from ...ir import BITWISE_INTRINSIC_SIGNATURES
from .instruction_budget import natural_loop_block_labels, natural_loop_depths
from .liveness import analyze_interference_masks, analyze_liveness, instruction_use_def
from .registers import (
    CALLER_SAVED_ALLOCATABLE_REGISTERS,
    CALLEE_SAVED_ALLOCATABLE_REGISTERS,
    FULL_ALLOCATABLE_REGISTERS,
    XMM_ALLOCATABLE_REGISTERS,
)


@dataclass(frozen=True, slots=True)
class AllocationPlan:
    allocations: dict[int, str | None]  # virtual register ID -> physical register name (or None)
    call_survivors: dict[int, frozenset[int]]
    address_taken: frozenset[int] = frozenset()
    hot_loop_spills: int = 0
    hot_spill_score: int = 0

    def physical_register(self, register: int) -> str | None:
        return self.allocations.get(register)

    def is_stack_resident(self, register: int) -> bool:
        return self.allocations.get(register) is None

    @property
    def used_physical_registers(self) -> tuple[str, ...]:
        used = {color for color in self.allocations.values() if color is not None}
        canonical_pool = FULL_ALLOCATABLE_REGISTERS
        return tuple(phys for phys in canonical_pool if phys in used)

    @property
    def has_any_allocations(self) -> bool:
        return any(color is not None for color in self.allocations.values())

    @property
    def stack_resident_registers(self) -> tuple[int, ...]:
        return tuple(sorted(r for r, color in self.allocations.items() if color is None))

    def call_survivors_for(self, instruction: object) -> frozenset[int]:
        return self.call_survivors.get(id(instruction), frozenset())


def block_loop_weights(
    function: AssemblyFunction,
    loop_blocks: set[str] | frozenset[str] | None = None,
) -> dict[str, int]:
    """Return per-block execution weight (1 for cold/slow/guard, 10**depth for hot loops)."""
    if loop_blocks is None:
        loop_blocks = natural_loop_block_labels(function)
    if not loop_blocks:
        return {block.label: 1 for block in function.blocks}
    loop_depths = natural_loop_depths(function)
    has_fast_counterpart: set[str] = set()
    vec_tail_headers: set[str] = set()
    for block in function.blocks:
        lbl = block.label
        if "__fast_" in lbl:
            pos = lbl.find("__fast_")
            while pos != -1:
                has_fast_counterpart.add(lbl[:pos])
                pos = lbl.find("__fast_", pos + 7)
        if lbl.startswith(("vec_body_", "vec4_body_")):
            prefix_len = 9 if lbl.startswith("vec_body_") else 10
            hdr = lbl[prefix_len:]
            has_fast_counterpart.add(hdr)
            vec_tail_headers.add(hdr)
        elif lbl.startswith(("vec_header_", "vec4_header_")):
            prefix_len = 11 if lbl.startswith("vec_header_") else 12
            hdr = lbl[prefix_len:]
            has_fast_counterpart.add(hdr)
            vec_tail_headers.add(hdr)
    if vec_tail_headers:
        block_map = {b.label: b for b in function.blocks}
        for hdr in vec_tail_headers:
            hblk = block_map.get(hdr)
            if hblk is None or not hblk.instructions:
                continue
            for tgt in hblk.instructions[-1].labels:
                if tgt == hdr or tgt.startswith(("vec_", "vec4_")):
                    continue
                tblk = block_map.get(tgt)
                if tblk is not None and tblk.instructions and hdr in tblk.instructions[-1].labels:
                    has_fast_counterpart.add(tgt)
    weights: dict[str, int] = {}
    for block in function.blocks:
        lbl = block.label
        if (
            lbl in has_fast_counterpart
            or "__slow_" in lbl
            or lbl.startswith(
                (
                    "__hp03_guard_",
                    "vec_pre_",
                    "vec_bnd_",
                    "vec_alias_",
                    "vec_preloop_",
                    "vec_init_",
                    "vec_reduce_",
                    "vec_exit_",
                    "vec4_pre_",
                    "vec4_fma_",
                    "vec4_bnd_",
                    "vec4_alias_",
                    "vec4_preloop_",
                    "vec4_init_",
                    "vec4_reduce_",
                    "vec4_exit_",
                    "vec4u_exit_",
                )
            )
            or lbl.endswith(("_f0", "_f1"))
        ):
            weights[lbl] = 1
        else:
            depth = loop_depths.get(lbl, 0)
            weights[lbl] = 10 ** min(depth, 3) if depth > 0 else 1
    return weights


def analyze_allocation(
    function: AssemblyFunction,
    *,
    reserved_registers: frozenset[str] = frozenset(),
    ignore_proven_slice_lengths: bool = False,
    liveness: object | None = None,
    ignored_registers: frozenset[int] = frozenset(),
) -> AllocationPlan:
    """Perform deterministic physical register allocation on an AssemblyFunction."""
    # 1. Collect all virtual registers used/defined/live in the function
    raw_vregs = set()
    for param in function.parameters:
        raw_vregs.add(param.register)
    for block in function.blocks:
        for inst in block.instructions:
            raw_vregs.update(inst.registers)
    all_vregs = raw_vregs - ignored_registers if ignored_registers else raw_vregs
    ignore_mask = 0
    for r in ignored_registers:
        ignore_mask |= 1 << r

    reg_types = function.all_register_types
    # Address-taken referents are canonical stack values for the whole
    # function.  The reference scalar itself remains allocatable.
    _addr_taken_regs: set[int] = set()
    for instruction in function.instructions:
        if (
            instruction.opcode.name == "TADDR"
            and instruction.memory is None
            and len(instruction.registers) == 2
        ):
            _addr_taken_regs.add(instruction.registers[1])
        elif instruction.opcode.name == "TAGGADDR":
            _addr_taken_regs.update(instruction.registers[1:])
    address_taken = frozenset(_addr_taken_regs)
    # 128-bit/256-bit vector registers (F64X2/F64X4) can live in xmm2..xmm15 (ymm2..ymm15) when not call-crossing, never in GP registers.
    vector_vregs = frozenset(
        reg for reg, reg_type in reg_types.items() if reg_type.value in {"f64x2", "f64x4"}
    )

    # 2. Build interference graph (fast bitmask accumulation when liveness is not precomputed)
    tcall_op = AssemblyOpcode.TCALL
    inline_callees = set(BITWISE_INTRINSIC_SIGNATURES) | {"sqrt"}
    if liveness is None:
        adj_mask, call_survivors = analyze_interference_masks(
            function,
            raw_vregs,
            ignore_proven_slice_lengths=ignore_proven_slice_lengths,
            bitwise_callees=inline_callees,
        )
        if ignored_registers:
            call_survivors = {
                k: v - ignored_registers for k, v in call_survivors.items()
            }
        interferences: dict[int, set[int]] = {}
        for r in all_vregs:
            m = adj_mask.get(r, 0) & ~(1 << r) & ~ignore_mask
            nbrs: set[int] = set()
            while m:
                lsb = m & -m
                nbrs.add(lsb.bit_length() - 1)
                m ^= lsb
            interferences[r] = nbrs
    else:
        interferences = {r: set() for r in all_vregs}
        seen_cliques: set[frozenset[int]] = set()
        call_survivors = {}
        for block_liveness in liveness.blocks.values():
            for inst_liveness in block_liveness.instructions:
                lb = (
                    inst_liveness.live_before - ignored_registers
                    if ignored_registers
                    else inst_liveness.live_before
                )
                if len(lb) > 1 and lb not in seen_cliques:
                    seen_cliques.add(lb)
                    for r in lb:
                        interferences[r].update(lb)

                la = (
                    inst_liveness.live_after - ignored_registers
                    if ignored_registers
                    else inst_liveness.live_after
                )
                if len(la) > 1 and la not in seen_cliques:
                    seen_cliques.add(la)
                    for r in la:
                        interferences[r].update(la)

                # Each DEF interferes with each register in live_after (except itself).
                ins_defs = (
                    inst_liveness.defs - ignored_registers
                    if ignored_registers
                    else inst_liveness.defs
                )
                if ins_defs and la:
                    for d in ins_defs:
                        interferences[d].update(la)
                    for r in la:
                        interferences[r].update(ins_defs)

                if inst_liveness.instruction.opcode is tcall_op and inst_liveness.instruction.callee not in inline_callees:
                    call_survivors[id(inst_liveness.instruction)] = (lb & la) - ins_defs

        for r, nbrs in interferences.items():
            nbrs.discard(r)

    if ignored_registers:
        for nbrs in interferences.values():
            nbrs.difference_update(ignored_registers)

    # 4. Move-coalescing hints & loop-weighted biased greedy coloring
    def get_degree(r: int) -> int:
        return len(interferences[r])

    call_crossing = set().union(*call_survivors.values()) if call_survivors else set()
    f64_regs = {r for r, t in reg_types.items() if t is AssemblyType.F64}

    has_tmov = any(
        inst.opcode.value == "TMOV" and len(inst.registers) == 2
        for block in function.blocks
        for inst in block.instructions
    )
    loop_blocks: frozenset[str] = natural_loop_block_labels(function) if has_tmov else frozenset()

    move_partners: dict[int, dict[int, int]] = {}
    if has_tmov:
        for block in function.blocks:
            move_weight = 10 if block.label in loop_blocks else 1
            for inst in block.instructions:
                if inst.opcode.value != "TMOV" or len(inst.registers) != 2:
                    continue
                dst, src = inst.registers
                if (
                    dst == src
                    or dst in address_taken
                    or src in address_taken
                    or dst in ignored_registers
                    or src in ignored_registers
                ):
                    continue
                if src in interferences[dst]:
                    continue
                if (dst in f64_regs) != (src in f64_regs) or (dst in vector_vregs) != (src in vector_vregs):
                    continue
                move_partners.setdefault(dst, {})[src] = move_partners.get(dst, {}).get(src, 0) + move_weight
                move_partners.setdefault(src, {})[dst] = move_partners.get(src, {}).get(dst, 0) + move_weight

    def _greedy_color(order: list[int]) -> dict[int, str | None]:
        result: dict[int, str | None] = {}
        for node in order:
            if node in address_taken:
                result[node] = None
                continue
            neighbor_colors = {
                result[nb] for nb in interferences[node]
                if nb in result and result[nb] is not None
            }
            if node in vector_vregs:
                physical_pool = (
                    XMM_ALLOCATABLE_REGISTERS if node not in call_crossing else ()
                )
            elif node in f64_regs and node not in call_crossing:
                physical_pool = (
                    *XMM_ALLOCATABLE_REGISTERS,
                    *CALLER_SAVED_ALLOCATABLE_REGISTERS,
                    *CALLEE_SAVED_ALLOCATABLE_REGISTERS,
                )
            else:
                physical_pool = (
                    (*CALLEE_SAVED_ALLOCATABLE_REGISTERS, *CALLER_SAVED_ALLOCATABLE_REGISTERS)
                    if node in call_crossing
                    else (*CALLER_SAVED_ALLOCATABLE_REGISTERS, *CALLEE_SAVED_ALLOCATABLE_REGISTERS)
                )
            eligible = [
                register for register in physical_pool
                if register not in reserved_registers and register not in neighbor_colors
            ]
            if not eligible:
                result[node] = None
                continue

            partners = move_partners.get(node)
            chosen_phys = eligible[0]
            if partners:
                eligible_set = set(eligible)
                pref_scores: dict[str, int] = {}
                avoid_scores: dict[str, int] = {}
                for partner, weight in partners.items():
                    partner_color = result.get(partner)
                    if partner_color is not None:
                        if partner_color in eligible_set:
                            pref_scores[partner_color] = pref_scores.get(partner_color, 0) + weight
                    else:
                        for nb in interferences[partner]:
                            nb_color = result.get(nb)
                            if nb_color is not None and nb_color in eligible_set:
                                avoid_scores[nb_color] = avoid_scores.get(nb_color, 0) + weight
                if pref_scores:
                    chosen_phys = max(
                        eligible,
                        key=lambda phys: (pref_scores.get(phys, 0), -avoid_scores.get(phys, 0)),
                    )
                elif avoid_scores:
                    chosen_phys = min(eligible, key=lambda phys: avoid_scores.get(phys, 0))

            result[node] = chosen_phys
        return result

    default_order = sorted(all_vregs, key=lambda r: (-get_degree(r), r))
    colors = _greedy_color(default_order)
    spills_default = sum(1 for r, c in colors.items() if c is None and r not in address_taken)
    hot_loop_spills = 0
    hot_spill_score = 0
    if spills_default > 0:
        if not loop_blocks and not has_tmov:
            loop_blocks = natural_loop_block_labels(function)

        # Collect single-definition TCONST/TCONST_STR registers and per-vreg use weights.
        # Rematerializing/reading constants on stack does not fight live computational
        # temporaries for callee-saved GPRs when live pressure exceeds 11 registers.
        param_regs = {p.register for p in function.parameters}
        vreg_def_counts: dict[int, int] = {}
        const_def_candidates: set[int] = set()
        for block in function.blocks:
            for inst in block.instructions:
                _, d_set = instruction_use_def(
                    inst,
                    ignore_proven_slice_lengths=ignore_proven_slice_lengths,
                )
                for reg in d_set:
                    if reg in all_vregs:
                        vreg_def_counts[reg] = vreg_def_counts.get(reg, 0) + 1
                if (
                    inst.opcode in {AssemblyOpcode.TCONST, AssemblyOpcode.TCONST_STR}
                    and inst.registers
                    and inst.registers[0] in all_vregs
                ):
                    const_def_candidates.add(inst.registers[0])
        single_const_defs = {
            r for r in const_def_candidates
            if r not in param_regs and vreg_def_counts.get(r, 0) == 1
        }

        block_weights = (
            block_loop_weights(function, loop_blocks=loop_blocks)
            if loop_blocks
            else {b.label: 1 for b in function.blocks}
        )
        loop_weights: dict[int, int] = {}
        hot_vregs: set[int] = set()
        for block in function.blocks:
            w = block_weights[block.label]
            for inst in block.instructions:
                uses, defs = instruction_use_def(
                    inst,
                    ignore_proven_slice_lengths=ignore_proven_slice_lengths,
                )
                regs = set(uses | defs)
                if ignore_proven_slice_lengths and inst.bounds_proven:
                    if inst.opcode in {AssemblyOpcode.TVEC_LOAD_F64X2, AssemblyOpcode.TVEC_LOAD_F64X4} and len(inst.registers) > 2:
                        regs.discard(inst.registers[2])
                    elif inst.opcode in {AssemblyOpcode.TVEC_STORE_F64X2, AssemblyOpcode.TVEC_STORE_F64X4} and len(inst.registers) > 1:
                        regs.discard(inst.registers[1])
                if ignored_registers:
                    regs.difference_update(ignored_registers)
                if w >= 10:
                    hot_vregs.update(regs)
                for reg in regs:
                    loop_weights[reg] = loop_weights.get(reg, 0) + w

        def _plan_score(cand: dict[int, str | None]) -> tuple[int, int, int, int]:
            hot_score = sum(
                loop_weights.get(r, 0)
                for r, c in cand.items()
                if c is None and r not in address_taken and r in hot_vregs
            )
            hot_cnt = sum(
                1
                for r, c in cand.items()
                if c is None and r not in address_taken and r in hot_vregs
            )
            dyn_weight_spills = sum(
                loop_weights.get(r, 1)
                for r, c in cand.items()
                if c is None and r not in address_taken and r not in single_const_defs
            )
            total_cnt = sum(
                1 for r, c in cand.items() if c is None and r not in address_taken
            )
            return (hot_score, hot_cnt, dyn_weight_spills, total_cnt)

        best_score = _plan_score(colors)
        if loop_blocks:
            loop_order = sorted(all_vregs, key=lambda r: (-loop_weights.get(r, 0), -get_degree(r), r))
            loop_colors = _greedy_color(loop_order)
            loop_score = _plan_score(loop_colors)
            if loop_score < best_score:
                colors = loop_colors
                best_score = loop_score

        dyn_order = sorted(
            all_vregs,
            key=lambda r: (
                0 if r in hot_vregs else 1,
                1 if r in single_const_defs else 0,
                -loop_weights.get(r, 0),
                get_degree(r),
                r,
            ),
        )
        dyn_colors = _greedy_color(dyn_order)
        dyn_score = _plan_score(dyn_colors)
        if dyn_score < best_score:
            colors = dyn_colors
            best_score = dyn_score

        hot_spill_score, hot_loop_spills, _, _ = best_score

    assert set(color for color in colors.values() if color) <= (
        set(FULL_ALLOCATABLE_REGISTERS) | set(XMM_ALLOCATABLE_REGISTERS)
    )
    return AllocationPlan(
        allocations=colors,
        call_survivors=call_survivors,
        address_taken=address_taken,
        hot_loop_spills=hot_loop_spills,
        hot_spill_score=hot_spill_score,
    )


@dataclass(frozen=True, slots=True)
class AllocationDiagnostics:
    """Structured register-allocation & move-coalescing diagnostics for a function."""

    function_name: str
    total_vregs: int
    allocated_vregs: int
    stack_resident_vregs: int
    address_taken_vregs: int
    f64_vregs: int
    f64_xmm_allocated: int
    f64_gpr_call_crossing: int
    f64_spilled: int
    tmov_total: int
    tmov_same_color: int
    tmov_diff_color: int
    tmov_f64_total: int
    tmov_f64_same_color: int
    tmov_f64_diff_color: int
    used_physical_registers: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "function_name": self.function_name,
            "total_vregs": self.total_vregs,
            "allocated_vregs": self.allocated_vregs,
            "stack_resident_vregs": self.stack_resident_vregs,
            "address_taken_vregs": self.address_taken_vregs,
            "f64_vregs": self.f64_vregs,
            "f64_xmm_allocated": self.f64_xmm_allocated,
            "f64_gpr_call_crossing": self.f64_gpr_call_crossing,
            "f64_spilled": self.f64_spilled,
            "tmov_total": self.tmov_total,
            "tmov_same_color": self.tmov_same_color,
            "tmov_diff_color": self.tmov_diff_color,
            "tmov_f64_total": self.tmov_f64_total,
            "tmov_f64_same_color": self.tmov_f64_same_color,
            "tmov_f64_diff_color": self.tmov_f64_diff_color,
            "used_physical_registers": list(self.used_physical_registers),
        }


def analyze_allocation_diagnostics(
    function: AssemblyFunction,
    plan: AllocationPlan | None = None,
    *,
    reserved_registers: frozenset[str] = frozenset(),
) -> AllocationDiagnostics:
    """Compute register-allocation and TMOV coalescing telemetry for a function."""
    resolved = plan if plan is not None else analyze_allocation(function, reserved_registers=reserved_registers)
    reg_types = function.all_register_types
    total_vregs = len(resolved.allocations)
    allocated_vregs = sum(1 for c in resolved.allocations.values() if c is not None)
    address_taken_vregs = len(resolved.address_taken & set(resolved.allocations))
    stack_resident_vregs = sum(
        1 for r, c in resolved.allocations.items() if c is None and r not in resolved.address_taken
    )

    f64_vregs = 0
    f64_xmm = 0
    f64_gpr = 0
    f64_spilled = 0
    for r, phys in resolved.allocations.items():
        if reg_types.get(r) is AssemblyType.F64:
            f64_vregs += 1
            if phys is None:
                f64_spilled += 1
            elif phys.startswith("xmm"):
                f64_xmm += 1
            else:
                f64_gpr += 1

    tmov_total = tmov_same = tmov_diff = 0
    tmov_f64_total = tmov_f64_same = tmov_f64_diff = 0
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode.value == "TMOV" and len(ins.registers) == 2:
                dst, src = ins.registers
                pd, ps = resolved.physical_register(dst), resolved.physical_register(src)
                is_f64 = reg_types.get(dst) is AssemblyType.F64
                tmov_total += 1
                if is_f64:
                    tmov_f64_total += 1
                if pd is not None and pd == ps:
                    tmov_same += 1
                    if is_f64:
                        tmov_f64_same += 1
                else:
                    tmov_diff += 1
                    if is_f64:
                        tmov_f64_diff += 1

    return AllocationDiagnostics(
        function_name=function.name,
        total_vregs=total_vregs,
        allocated_vregs=allocated_vregs,
        stack_resident_vregs=stack_resident_vregs,
        address_taken_vregs=address_taken_vregs,
        f64_vregs=f64_vregs,
        f64_xmm_allocated=f64_xmm,
        f64_gpr_call_crossing=f64_gpr,
        f64_spilled=f64_spilled,
        tmov_total=tmov_total,
        tmov_same_color=tmov_same,
        tmov_diff_color=tmov_diff,
        tmov_f64_total=tmov_f64_total,
        tmov_f64_same_color=tmov_f64_same,
        tmov_f64_diff_color=tmov_f64_diff,
        used_physical_registers=resolved.used_physical_registers,
    )
