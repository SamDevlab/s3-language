"""HP-03: Loop Induction-Variable Bounds Analysis & Safe Loop Versioning for Slices."""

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
from .instruction_budget import natural_loop_block_labels


def _successors(block: AssemblyBlock, known: set[str]) -> list[str]:
    if not block.instructions:
        return []
    term = block.instructions[-1]
    if term.opcode is AssemblyOpcode.TJMP:
        return [lbl for lbl in term.labels[:1] if lbl in known]
    if term.opcode is AssemblyOpcode.TBR3:
        return [lbl for lbl in term.labels if lbl in known]
    return []


def _find_natural_loops(function: AssemblyFunction) -> list[tuple[str, set[str]]]:
    blocks = function.blocks
    if not blocks:
        return []
    label_to_orig = {b.label: i for i, b in enumerate(blocks)}
    t_jmp = AssemblyOpcode.TJMP
    t_br3 = AssemblyOpcode.TBR3
    succs_orig: list[list[int]] = []
    for b in blocks:
        if not b.instructions:
            succs_orig.append([])
            continue
        term = b.instructions[-1]
        if term.opcode is t_jmp:
            tl = term.labels[0]
            succs_orig.append([label_to_orig[tl]] if tl in label_to_orig else [])
        elif term.opcode is t_br3:
            seen: list[int] = []
            for tl in term.labels:
                if tl in label_to_orig:
                    ti = label_to_orig[tl]
                    if ti not in seen:
                        seen.append(ti)
            succs_orig.append(seen)
        else:
            succs_orig.append([])

    visited = [False] * len(blocks)
    visited[0] = True
    postorder: list[int] = []
    stack: list[tuple[int, int]] = [(0, 0)]
    while stack:
        cur, s_idx = stack[-1]
        nbrs = succs_orig[cur]
        if s_idx < len(nbrs):
            stack[-1] = (cur, s_idx + 1)
            nxt = nbrs[s_idx]
            if not visited[nxt]:
                visited[nxt] = True
                stack.append((nxt, 0))
        else:
            stack.pop()
            postorder.append(cur)

    rpo_orig = list(reversed(postorder))
    rpo_map = {orig_i: rpo_i for rpo_i, orig_i in enumerate(rpo_orig)}
    n_reach = len(rpo_orig)
    succs_r = [[rpo_map[s] for s in succs_orig[orig_i] if s in rpo_map] for orig_i in rpo_orig]
    preds_r: list[list[int]] = [[] for _ in range(n_reach)]
    for u, ds in enumerate(succs_r):
        for v in ds:
            preds_r[v].append(u)

    all_mask = (1 << n_reach) - 1
    doms = [all_mask] * n_reach
    doms[0] = 1
    changed = True
    while changed:
        changed = False
        for i in range(1, n_reach):
            inc = preds_r[i]
            if inc:
                common = all_mask
                for p in inc:
                    common &= doms[p]
            else:
                common = 0
            upd = (1 << i) | common
            if upd != doms[i]:
                doms[i] = upd
                changed = True

    loops_by_header: dict[int, int] = {}
    for tail in range(n_reach):
        tail_dom = doms[tail]
        for head in succs_r[tail]:
            if not ((tail_dom >> head) & 1):
                continue
            loop_mask = loops_by_header.get(head, 0) | (1 << head) | (1 << tail)
            wl = [tail]
            while wl:
                cur = wl.pop()
                for p in preds_r[cur]:
                    p_bit = 1 << p
                    if not (loop_mask & p_bit) and ((doms[p] >> head) & 1):
                        loop_mask |= p_bit
                        wl.append(p)
            loops_by_header[head] = loop_mask

    orig_loops: dict[int, set[str]] = {}
    for head_rpo, mask in loops_by_header.items():
        header_orig = rpo_orig[head_rpo]
        lbls: set[str] = set()
        m = mask
        while m:
            lsb = m & -m
            lbls.add(blocks[rpo_orig[lsb.bit_length() - 1]].label)
            m ^= lsb
        orig_loops[header_orig] = lbls

    return [(blocks[i].label, orig_loops[i]) for i in range(len(blocks)) if i in orig_loops]


def _const_ints_and_immutable_mems(
    function: AssemblyFunction,
    loop_blocks: set[str],
) -> tuple[dict[int, int], set[int], set[int]]:
    """Return (const_regs, written_regs_in_loop, written_mems_in_loop)."""
    defs: dict[int, int] = {}
    const_candidates: dict[int, int] = {}
    written_regs_in_loop: set[int] = set()
    written_mems_in_loop: set[int] = set()

    for block in function.blocks:
        in_loop = block.label in loop_blocks
        for ins in block.instructions:
            if ins.opcode is AssemblyOpcode.TCALL:
                w = ins.registers[: ins.result_width]
            elif ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE} or ins.is_terminator or not ins.registers:
                w = ()
            else:
                w = (ins.registers[0],)
            for r in w:
                defs[r] = defs.get(r, 0) + 1
                if in_loop:
                    written_regs_in_loop.add(r)
            if ins.opcode is AssemblyOpcode.TCONST and isinstance(ins.immediate, int) and ins.registers:
                const_candidates[ins.registers[0]] = ins.immediate
            if in_loop and ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None:
                written_mems_in_loop.add(ins.memory)

    const_regs = {r: v for r, v in const_candidates.items() if defs.get(r, 0) == 1}
    # Propagate single-def constants stored into immutable memory objects
    mem_stores: dict[int, list[int]] = {}
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None and len(ins.registers) == 2:
                mem_stores.setdefault(ins.memory, []).append(ins.registers[1])
    immutable_mem_consts: dict[int, int] = {}
    for m_idx, vals in mem_stores.items():
        if m_idx not in written_mems_in_loop and len(vals) == 1 and vals[0] in const_regs:
            immutable_mem_consts[m_idx] = const_regs[vals[0]]
    for block in function.blocks:
        for ins in block.instructions:
            if (
                ins.opcode is AssemblyOpcode.TLOAD
                and ins.memory in immutable_mem_consts
                and len(ins.registers) == 2
                and const_regs.get(ins.registers[1]) == 0
                and defs.get(ins.registers[0], 0) == 1
            ):
                const_regs[ins.registers[0]] = immutable_mem_consts[ins.memory]

    return const_regs, written_regs_in_loop, written_mems_in_loop


def _analyze_header_iv(
    function: AssemblyFunction,
    header_lbl: str,
    loop_blocks: set[str],
    const_regs: dict[int, int],
    written_regs_in_loop: set[int],
    written_mems_in_loop: set[int],
    *,
    preheader_lbl: str | None = None,
) -> tuple[int, int | None, int | None, int, int] | None:
    """Return (mem_i, init_const, init_reg, bound_reg, step_code) for `i < bound_reg`."""
    block_map = {b.label: b for b in function.blocks}
    header = block_map[header_lbl]
    if len(header.instructions) < 4:
        return None
    term = header.instructions[-1]
    if term.opcode is not AssemblyOpcode.TBR3 or len(term.labels) != 3:
        return None
    # True branch must be labels[0], and exits must be outside loop_blocks
    if term.labels[0] not in loop_blocks or term.labels[1] in loop_blocks or term.labels[2] in loop_blocks:
        return None
    rel_reg = term.registers[0]

    # Support both fused 3-reg TREL(rel, i_reg, bound_reg, immediate=2) for `<`
    # and unfused TCMP(cmp, i_reg, bound_reg) + TREL(rel, cmp, immediate=2).
    trel = next(
        (ins for ins in reversed(header.instructions[:-1]) if ins.opcode is AssemblyOpcode.TREL and ins.registers and ins.registers[0] == rel_reg),
        None,
    )
    if trel is None or trel.immediate != 2:
        return None
    if len(trel.registers) == 3:
        _, i_reg, bound_reg = trel.registers
    elif len(trel.registers) == 2:
        cmp_reg = trel.registers[1]
        tcmp = next(
            (ins for ins in reversed(header.instructions[:-1]) if ins.opcode is AssemblyOpcode.TCMP and ins.registers and ins.registers[0] == cmp_reg),
            None,
        )
        if tcmp is None or len(tcmp.registers) != 3:
            return None
        _, i_reg, bound_reg = tcmp.registers
    else:
        return None
    if bound_reg in written_regs_in_loop:
        tload_b = next(
            (
                ins
                for ins in reversed(header.instructions[:-1])
                if ins.opcode is AssemblyOpcode.TLOAD and ins.registers and ins.registers[0] == bound_reg
            ),
            None,
        )
        if (
            preheader_lbl is None
            or tload_b is None
            or tload_b.memory is None
            or const_regs.get(tload_b.registers[1]) != 0
            or tload_b.memory in written_mems_in_loop
        ):
            return None
        bound_mem = tload_b.memory
        pre_block = block_map[preheader_lbl]
        pre_bound_stores = [
            ins.registers[1]
            for ins in pre_block.instructions
            if ins.opcode is AssemblyOpcode.TSTORE
            and ins.memory == bound_mem
            and len(ins.registers) == 2
            and const_regs.get(ins.registers[0]) == 0
        ]
        # Ensure no TADDR/TAGGADDR escapes bound_mem
        if len(pre_bound_stores) != 1 or any(
            ins.opcode in {AssemblyOpcode.TADDR, AssemblyOpcode.TAGGADDR} and ins.memory == bound_mem
            for b in function.blocks
            for ins in b.instructions
        ):
            return None
        bound_reg = pre_bound_stores[0]

    # i_reg must come from TLOAD of scalar memory mem_i with index 0
    tload_i = next(
        (ins for ins in reversed(header.instructions[:-1]) if ins.opcode is AssemblyOpcode.TLOAD and ins.registers and ins.registers[0] == i_reg),
        None,
    )
    if tload_i is None or tload_i.memory is None or const_regs.get(tload_i.registers[1]) != 0:
        return None
    mem_i = tload_i.memory
    if mem_i not in written_mems_in_loop:
        return None

    # Check all TSTOREs to mem_i outside vs inside loop_blocks:
    # Outside loop: either single global store or single store in preheader block.
    # Inside loop: single store of (tload(mem_i) + const_step > 0).
    outside_stores: list[int] = []
    preheader_stores: list[int] = []
    inside_stores: list[tuple[str, int, int]] = []
    for b in function.blocks:
        for idx, ins in enumerate(b.instructions):
            if ins.opcode is AssemblyOpcode.TSTORE and ins.memory == mem_i and len(ins.registers) == 2:
                if const_regs.get(ins.registers[0]) != 0:
                    return None
                if b.label in loop_blocks:
                    inside_stores.append((b.label, idx, ins.registers[1]))
                else:
                    outside_stores.append(ins.registers[1])
                    if preheader_lbl is not None and b.label == preheader_lbl:
                        preheader_stores.append(ins.registers[1])

    if len(inside_stores) != 1:
        return None
    init_val_reg: int | None = None
    if len(outside_stores) == 1:
        init_val_reg = outside_stores[0]
    elif len(preheader_stores) == 1:
        # When preheader unconditionally stores initial value into mem_i, entry
        # initialization through that single preheader is guaranteed.
        init_val_reg = preheader_stores[0]
    else:
        return None

    init_const: int | None = None
    init_reg: int | None = None
    if init_val_reg in const_regs:
        init_const = const_regs[init_val_reg]
        if init_const < 0:
            return None
    else:
        if preheader_lbl is None or function.all_register_types.get(init_val_reg) is not AssemblyType.I64:
            return None
        init_reg = init_val_reg

    sb_lbl, s_idx, next_reg = inside_stores[0]
    sb = block_map[sb_lbl]
    tadd = next(
        (ins for ins in reversed(sb.instructions[:s_idx]) if ins.opcode is AssemblyOpcode.TADD and ins.registers and ins.registers[0] == next_reg),
        None,
    )
    if tadd is None or len(tadd.registers) != 3:
        return None
    _, lhs, rhs = tadd.registers
    # One operand must be TLOAD(mem_i, 0) in sb, other must be const > 0
    step_val = None
    iv_read_reg = None
    if rhs in const_regs and const_regs[rhs] > 0:
        step_val = const_regs[rhs]
        iv_read_reg = lhs
    elif lhs in const_regs and const_regs[lhs] > 0:
        step_val = const_regs[lhs]
        iv_read_reg = rhs
    if step_val is None or iv_read_reg is None:
        return None
    iv_load = next(
        (ins for ins in reversed(sb.instructions[:s_idx]) if ins.opcode is AssemblyOpcode.TLOAD and ins.registers and ins.registers[0] == iv_read_reg),
        None,
    )
    if iv_load is None or iv_load.memory != mem_i or const_regs.get(iv_load.registers[1]) != 0:
        return None

    return (mem_i, init_const, init_reg, bound_reg, 1)


def _block_defined_regs(block: AssemblyBlock) -> set[int]:
    out: set[int] = set()
    for ins in block.instructions:
        if ins.opcode is AssemblyOpcode.TCALL:
            out.update(ins.registers[: ins.result_width])
        elif ins.opcode not in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE} and not ins.is_terminator and ins.registers:
            out.add(ins.registers[0])
    return out


def _proven_slice_ops_in_loop(
    function: AssemblyFunction,
    loop_blocks: set[str],
    mem_i: int,
    init_const: int | None,
    bound_reg: int,
    const_regs: dict[int, int],
    written_regs_in_loop: set[int],
    written_mems_in_loop: set[int],
    *,
    preheader_lbl: str | None = None,
) -> tuple[set[tuple[str, int]], dict[int, int], dict[tuple[int, int], int]]:
    """Return (proven_sites, len_offsets, affine_len_reqs).

    - ``len_offsets[len_reg] = req_off`` requires ``bound_reg + req_off <= len_reg``.
    - ``affine_len_reqs[(len_reg, base_reg)] = req_off`` requires
      ``0 <= base_reg <= len_reg`` and ``bound_reg + req_off <= len_reg - base_reg``
      (proven via overflow-free preheader guards).
    """
    block_map = {b.label: b for b in function.blocks}
    reg_types = function.all_register_types
    proven: set[tuple[str, int]] = set()
    len_offsets: dict[int, int] = {}
    affine_len_reqs: dict[tuple[int, int], int] = {}

    # Collect registers proven initialized and available at the end of preheader:
    # parameters, entry-block defs (dominates everything), and preheader defs.
    safe_invariant_regs: set[int] = {p.register for p in function.parameters}
    if function.blocks:
        safe_invariant_regs.update(_block_defined_regs(function.blocks[0]))
    preheader_mem_to_reg: dict[int, int] = {}
    if preheader_lbl is not None and preheader_lbl in block_map:
        pre_block = block_map[preheader_lbl]
        safe_invariant_regs.update(_block_defined_regs(pre_block))
        escaped_mems = {
            ins.memory
            for b in function.blocks
            for ins in b.instructions
            if ins.opcode in {AssemblyOpcode.TADDR, AssemblyOpcode.TAGGADDR} and ins.memory is not None
        }
        pre_stores: dict[int, list[int]] = {}
        for ins in pre_block.instructions:
            if (
                ins.opcode is AssemblyOpcode.TSTORE
                and ins.memory is not None
                and len(ins.registers) == 2
                and const_regs.get(ins.registers[0]) == 0
                and ins.memory not in written_mems_in_loop
                and ins.memory not in escaped_mems
            ):
                pre_stores.setdefault(ins.memory, []).append(ins.registers[1])
        for m_idx, vals in pre_stores.items():
            if len(vals) == 1 and vals[0] in safe_invariant_regs and reg_types.get(vals[0]) is AssemblyType.I64:
                preheader_mem_to_reg[m_idx] = vals[0]

    def _resolve_invariant_base(reg: int, local_invariants: dict[int, int]) -> int | None:
        if reg in local_invariants:
            return local_invariants[reg]
        if (
            reg not in written_regs_in_loop
            and reg in safe_invariant_regs
            and reg not in const_regs
            and reg_types.get(reg) is AssemblyType.I64
        ):
            return reg
        return None

    for lbl in loop_blocks:
        block = block_map[lbl]
        iv_regs: set[int] = set()
        iv_offsets: dict[int, int] = {}
        affine_iv: dict[int, tuple[int, int]] = {}
        local_invariants: dict[int, int] = {}
        neg_consts: dict[int, int] = {}
        for idx, ins in enumerate(block.instructions):
            if ins.opcode is AssemblyOpcode.TLOAD and len(ins.registers) == 2 and const_regs.get(ins.registers[1]) == 0:
                dst = ins.registers[0]
                if ins.memory == mem_i:
                    iv_regs.add(dst)
                    iv_offsets[dst] = 0
                elif ins.memory in preheader_mem_to_reg:
                    local_invariants[dst] = preheader_mem_to_reg[ins.memory]
            elif ins.opcode is AssemblyOpcode.TMOV and len(ins.registers) == 2:
                dst, src = ins.registers
                if src in iv_offsets:
                    iv_offsets[dst] = iv_offsets[src]
                    if src in iv_regs:
                        iv_regs.add(dst)
                elif src in affine_iv:
                    affine_iv[dst] = affine_iv[src]
                elif src in local_invariants:
                    local_invariants[dst] = local_invariants[src]
            elif ins.opcode is AssemblyOpcode.TINV and len(ins.registers) == 2 and ins.registers[1] in const_regs:
                neg_consts[ins.registers[0]] = -const_regs[ins.registers[1]]
            elif ins.opcode is AssemblyOpcode.TADD and len(ins.registers) == 3:
                dst, lhs, rhs = ins.registers
                if lhs in iv_regs and rhs in const_regs and const_regs[rhs] >= 0:
                    iv_offsets[dst] = const_regs[rhs]
                elif rhs in iv_regs and lhs in const_regs and const_regs[lhs] >= 0:
                    iv_offsets[dst] = const_regs[lhs]
                elif init_const is not None and lhs in iv_regs and rhs in neg_consts and 0 <= -neg_consts[rhs] <= init_const:
                    iv_offsets[dst] = neg_consts[rhs]
                elif init_const is not None and rhs in iv_regs and lhs in neg_consts and 0 <= -neg_consts[lhs] <= init_const:
                    iv_offsets[dst] = neg_consts[lhs]
                elif lhs in iv_offsets and iv_offsets[lhs] >= 0:
                    base = _resolve_invariant_base(rhs, local_invariants)
                    if base is not None:
                        affine_iv[dst] = (base, iv_offsets[lhs])
                elif rhs in iv_offsets and iv_offsets[rhs] >= 0:
                    base = _resolve_invariant_base(lhs, local_invariants)
                    if base is not None:
                        affine_iv[dst] = (base, iv_offsets[rhs])
                elif lhs in affine_iv and rhs in const_regs and const_regs[rhs] >= 0:
                    base, off = affine_iv[lhs]
                    affine_iv[dst] = (base, off + const_regs[rhs])
                elif rhs in affine_iv and lhs in const_regs and const_regs[lhs] >= 0:
                    base, off = affine_iv[rhs]
                    affine_iv[dst] = (base, off + const_regs[lhs])
            elif ins.opcode in {AssemblyOpcode.TSLOAD, AssemblyOpcode.TSSTORE}:
                if ins.opcode is AssemblyOpcode.TSLOAD:
                    _, _, len_reg, idx_reg = ins.registers
                else:
                    _, len_reg, idx_reg, _ = ins.registers
                if len_reg not in written_regs_in_loop:
                    if idx_reg in iv_offsets:
                        off = iv_offsets[idx_reg]
                        req_off = max(0, off)
                        proven.add((lbl, idx))
                        len_offsets[len_reg] = max(len_offsets.get(len_reg, 0), req_off)
                    elif idx_reg in affine_iv:
                        base_reg, off = affine_iv[idx_reg]
                        if off >= 0 and reg_types.get(len_reg) is AssemblyType.I64:
                            proven.add((lbl, idx))
                            key = (len_reg, base_reg)
                            affine_len_reqs[key] = max(affine_len_reqs.get(key, 0), off)

    return proven, len_offsets, affine_len_reqs


def _version_single_loop(
    cur_fn: AssemblyFunction,
    header_lbl: str,
    loop_blocks: set[str],
    *,
    keep_existing_as_fast: bool = False,
) -> tuple[AssemblyFunction, set[str]] | None:
    known = {b.label for b in cur_fn.blocks}
    block_map = {b.label: b for b in cur_fn.blocks}
    if header_lbl not in block_map:
        return None

    preheaders = [
        b
        for b in cur_fn.blocks
        if b.label not in loop_blocks and header_lbl in _successors(b, known)
    ]
    if len(preheaders) != 1:
        return None
    preheader = preheaders[0]
    if not preheader.instructions or preheader.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None

    const_regs, written_regs_in_loop, written_mems_in_loop = _const_ints_and_immutable_mems(
        cur_fn, loop_blocks
    )
    iv_info = _analyze_header_iv(
        cur_fn,
        header_lbl,
        loop_blocks,
        const_regs,
        written_regs_in_loop,
        written_mems_in_loop,
        preheader_lbl=preheader.label,
    )
    if iv_info is None:
        return None
    mem_i, init_const, init_reg, bound_reg, _ = iv_info

    reg_types = cur_fn.all_register_types
    if reg_types.get(bound_reg) not in {AssemblyType.I64, AssemblyType.TRYTE}:
        return None

    proven_sites, len_offsets, affine_len_reqs = _proven_slice_ops_in_loop(
        cur_fn,
        loop_blocks,
        mem_i,
        init_const,
        bound_reg,
        const_regs,
        written_regs_in_loop,
        written_mems_in_loop,
        preheader_lbl=preheader.label,
    )
    if not proven_sites or (not len_offsets and not affine_len_reqs):
        return None

    # Case A: Direct static proof (init_const >= 0, bound_reg == len_reg, req_off == 0, no affine reqs)
    if (
        not affine_len_reqs
        and init_const is not None
        and set(len_offsets.keys()) == {bound_reg}
        and len_offsets[bound_reg] == 0
    ):
        new_blocks = []
        for b in cur_fn.blocks:
            if b.label in loop_blocks:
                new_insns = tuple(
                    replace(ins, bounds_proven=True) if (b.label, i) in proven_sites else ins
                    for i, ins in enumerate(b.instructions)
                )
                new_blocks.append(replace(b, instructions=new_insns))
            else:
                new_blocks.append(b)
        return replace(cur_fn, blocks=tuple(new_blocks)), set(loop_blocks)

    # Case B: Safe Loop Versioning via preheader guards
    if reg_types.get(bound_reg) is not AssemblyType.I64:
        return None
    if any(reg_types.get(lr) is not AssemblyType.I64 for lr in len_offsets):
        return None
    if any(
        reg_types.get(lr) is not AssemblyType.I64 or reg_types.get(br) is not AssemblyType.I64
        for lr, br in affine_len_reqs
    ):
        return None

    next_reg = max(reg_types, default=-1) + 1
    extra_reg_types: list[tuple[int, AssemblyType]] = []

    def alloc_reg(t: AssemblyType) -> int:
        nonlocal next_reg
        r = next_reg
        next_reg += 1
        extra_reg_types.append((r, t))
        return r

    used_outside_loop: set[int] = set()
    for b in cur_fn.blocks:
        if b.label in loop_blocks:
            continue
        for ins in b.instructions:
            if ins.opcode is AssemblyOpcode.TCALL:
                used_outside_loop.update(ins.registers[ins.result_width :])
            elif ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE} or ins.is_terminator:
                used_outside_loop.update(ins.registers)
            elif len(ins.registers) > 1:
                used_outside_loop.update(ins.registers[1:])

    loop_def_regs: set[int] = set()
    for lbl in loop_blocks:
        for ins in block_map[lbl].instructions:
            if ins.opcode is AssemblyOpcode.TCALL:
                loop_def_regs.update(ins.registers[: ins.result_width])
            elif (
                ins.opcode not in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE}
                and not ins.is_terminator
                and ins.registers
            ):
                loop_def_regs.add(ins.registers[0])
    reg_remap = {
        r: alloc_reg(reg_types[r])
        for r in sorted(loop_def_regs - used_outside_loop)
        if r in reg_types
    }

    clone_suffix = f"__slow_{header_lbl}" if keep_existing_as_fast else f"__fast_{header_lbl}"
    lbl_remap = {lbl: f"{lbl}{clone_suffix}" for lbl in loop_blocks}
    cloned_blocks: list[AssemblyBlock] = []
    orig_proven_blocks: list[AssemblyBlock] = []
    for b in cur_fn.blocks:
        if b.label not in loop_blocks:
            continue
        cloned_insns: list[AssemblyInstruction] = []
        proven_insns: list[AssemblyInstruction] = []
        for idx, ins in enumerate(b.instructions):
            new_regs = tuple(reg_remap.get(r, r) for r in ins.registers)
            new_lbls = tuple(lbl_remap.get(l, l) for l in ins.labels)
            is_proven = (b.label, idx) in proven_sites
            if keep_existing_as_fast:
                proven_insns.append(replace(ins, bounds_proven=ins.bounds_proven or is_proven))
                cloned_insns.append(replace(ins, registers=new_regs, labels=new_lbls))
            else:
                cloned_insns.append(
                    replace(
                        ins,
                        registers=new_regs,
                        labels=new_lbls,
                        bounds_proven=ins.bounds_proven or is_proven,
                    )
                )
        cloned_blocks.append(AssemblyBlock(lbl_remap[b.label], tuple(cloned_insns)))
        if keep_existing_as_fast:
            orig_proven_blocks.append(AssemblyBlock(b.label, tuple(proven_insns)))

    fast_header = header_lbl if keep_existing_as_fast else lbl_remap[header_lbl]
    slow_header = lbl_remap[header_lbl] if keep_existing_as_fast else header_lbl

    # Guard kinds: (kind, reg_a, reg_b, param)
    guard_checks: list[tuple[str, int, int, int]] = []
    if init_reg is not None:
        guard_checks.append(("nonneg", init_reg, 0, 0))
    if affine_len_reqs:
        guard_checks.append(("nonneg", bound_reg, 0, 0))
    for len_reg, req_off in sorted(len_offsets.items()):
        guard_checks.append(("upper", len_reg, 0, req_off))
    for (len_reg, base_reg), req_off in sorted(affine_len_reqs.items()):
        guard_checks.append(("nonneg", base_reg, 0, 0))
        guard_checks.append(("le_reg", base_reg, len_reg, 0))
        rem_reg = alloc_reg(AssemblyType.I64)
        if req_off > 0:
            guard_checks.append(("affine_rem_ge_off", len_reg, base_reg, (rem_reg << 32) | req_off))
            guard_checks.append(("affine_bound_le_rem_off", rem_reg, 0, req_off))
        else:
            guard_checks.append(("affine_bound_le_rem", len_reg, base_reg, rem_reg))

    guard_blocks: list[AssemblyBlock] = []
    guard_entry_lbl = f"__hp03_guard_{header_lbl}_0"
    for g_idx, (kind, reg_a, reg_b, param) in enumerate(guard_checks):
        g_lbl = f"__hp03_guard_{header_lbl}_{g_idx}"
        next_lbl = (
            f"__hp03_guard_{header_lbl}_{g_idx + 1}"
            if g_idx + 1 < len(guard_checks)
            else fast_header
        )
        g_insns: list[AssemblyInstruction] = []
        c_rel = alloc_reg(AssemblyType.TRIT)
        if kind == "nonneg":
            c_zero = alloc_reg(AssemblyType.I64)
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TCONST, (c_zero,), immediate=0))
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, c_zero, reg_a), immediate=3)
            )
        elif kind == "le_reg":
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, reg_a, reg_b), immediate=3)
            )
        elif kind == "affine_bound_le_rem":
            # Guaranteed 0 <= base (reg_b) <= len (reg_a) from preceding guards -> TNDIFF cannot overflow.
            rem_r = param
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TNDIFF, (rem_r, reg_a, reg_b)))
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, bound_reg, rem_r), immediate=3)
            )
        elif kind == "affine_rem_ge_off":
            rem_r = param >> 32
            req_off = param & 0xFFFFFFFF
            c_off = alloc_reg(AssemblyType.I64)
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TNDIFF, (rem_r, reg_a, reg_b)))
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TCONST, (c_off,), immediate=req_off))
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, c_off, rem_r), immediate=3)
            )
        elif kind == "affine_bound_le_rem_off":
            # Preceding guard proved req_off <= rem (reg_a) -> TNDIFF cannot overflow.
            c_off = alloc_reg(AssemblyType.I64)
            rem2_r = alloc_reg(AssemblyType.I64)
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TCONST, (c_off,), immediate=param))
            g_insns.append(AssemblyInstruction(AssemblyOpcode.TNDIFF, (rem2_r, reg_a, c_off)))
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, bound_reg, rem2_r), immediate=3)
            )
        else:  # "upper"
            if param > 0:
                # Avoid bound_reg + param overflow by checking param <= len_reg first? Wait:
                # check bound_reg <= len_reg - param when param <= len_reg.
                c_off = alloc_reg(AssemblyType.I64)
                sum_r = alloc_reg(AssemblyType.I64)
                g_insns.append(AssemblyInstruction(AssemblyOpcode.TCONST, (c_off,), immediate=param))
                g_insns.append(AssemblyInstruction(AssemblyOpcode.TADD, (sum_r, bound_reg, c_off)))
                cmp_lhs = sum_r
            else:
                cmp_lhs = bound_reg
            g_insns.append(
                AssemblyInstruction(AssemblyOpcode.TREL, (c_rel, cmp_lhs, reg_a), immediate=3)
            )
        g_insns.append(
            AssemblyInstruction(
                AssemblyOpcode.TBR3,
                (c_rel,),
                labels=(next_lbl, slow_header, slow_header),
            )
        )
        guard_blocks.append(AssemblyBlock(g_lbl, tuple(g_insns)))

    new_preheader = replace(
        preheader,
        instructions=preheader.instructions[:-1]
        + (AssemblyInstruction(AssemblyOpcode.TJMP, labels=(guard_entry_lbl,)),),
    )

    orig_map = {b.label: b for b in orig_proven_blocks}
    updated_blocks: list[AssemblyBlock] = []
    for b in cur_fn.blocks:
        if b.label == preheader.label:
            updated_blocks.append(new_preheader)
            updated_blocks.extend(guard_blocks)
        elif b.label in orig_map:
            updated_blocks.append(orig_map[b.label])
        else:
            updated_blocks.append(b)
    updated_blocks.extend(cloned_blocks)

    updated_fn = replace(
        cur_fn,
        blocks=tuple(updated_blocks),
        register_types=cur_fn.register_types + tuple(extra_reg_types),
    )
    touched = set(loop_blocks) | set(lbl_remap.values())
    return updated_fn, touched


def eliminate_loop_bounds_checks_in_function(
    function: AssemblyFunction,
    *,
    max_loop_blocks: int | None = None,
) -> AssemblyFunction:
    if function.external or len(function.blocks) <= 1 or not function.slice_registers:
        return function

    loops = _find_natural_loops(function)
    if not loops:
        return function

    cur_fn = function
    # Process outermost / largest loops first so nested inner loops inside fast outer clones
    # preserve exact __fast_<outer_header> labels when subsequently specialized.
    loops_sorted = sorted(loops, key=lambda item: len(item[1]), reverse=True)
    already_versioned: set[str] = set()
    versioned_outer_fast_headers: set[str] = set()

    for header_lbl, loop_blocks in loops_sorted:
        if max_loop_blocks is not None and len(loop_blocks) > max_loop_blocks:
            continue
        if loop_blocks & already_versioned:
            continue
        versioned = _version_single_loop(cur_fn, header_lbl, loop_blocks, keep_existing_as_fast=False)
        if versioned is not None:
            cur_fn, touched = versioned
            already_versioned.update(touched)
            versioned_outer_fast_headers.add(f"{header_lbl}__fast_{header_lbl}")

    # Specialize nested inner loops inside newly cloned __fast_* outer loops in place
    # (`keep_existing_as_fast=True`) so original inner __fast_* block labels stay intact
    # while inner-loop slice checks (e.g. CSR vals[k], col_idx[k]) are hoisted to row preheaders.
    if versioned_outer_fast_headers and len(cur_fn.blocks) <= 256:
        inner_candidates = [
            (h, bs)
            for h, bs in _find_natural_loops(cur_fn)
            if h not in versioned_outer_fast_headers
            and all(
                "__fast_" in lbl and "__slow_" not in lbl and not lbl.startswith("__hp03_guard_")
                for lbl in bs
            )
        ]
        inner_sorted = sorted(inner_candidates, key=lambda item: len(item[1]), reverse=True)
        inner_versioned: set[str] = set()
        for header_lbl, loop_blocks in inner_sorted:
            if max_loop_blocks is not None and len(loop_blocks) > max_loop_blocks:
                continue
            if loop_blocks & inner_versioned:
                continue
            versioned = _version_single_loop(cur_fn, header_lbl, loop_blocks, keep_existing_as_fast=True)
            if versioned is not None:
                cur_fn, touched = versioned
                inner_versioned.update(touched)

    return cur_fn


def eliminate_loop_bounds_checks(program: AssemblyProgram) -> AssemblyProgram:
    return replace(
        program,
        functions=tuple(eliminate_loop_bounds_checks_in_function(fn) for fn in program.functions),
    )
