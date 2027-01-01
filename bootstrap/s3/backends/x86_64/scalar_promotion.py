"""Assembly-level Scalar Promotion (mem2reg for loop-carried scalars) in O1."""

from __future__ import annotations

from dataclasses import replace

from ...assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
)

_SCALAR_TYPES = frozenset({
    AssemblyType.TRIT,
    AssemblyType.TRYTE,
    AssemblyType.I64,
    AssemblyType.F64,
    AssemblyType.F64X2,
    AssemblyType.F64X4,
})
_ENABLE_LARGE_FN_CALL_LOOP_LOCAL: bool = False


def _const_zero_registers(function: AssemblyFunction) -> frozenset[int]:
    defs: dict[int, int] = {}
    zeros: set[int] = set()
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode is AssemblyOpcode.TCALL:
                for r in ins.registers[: ins.result_width]:
                    defs[r] = defs.get(r, 0) + 1
            elif ins.opcode not in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE} and not ins.is_terminator and ins.registers:
                r0 = ins.registers[0]
                defs[r0] = defs.get(r0, 0) + 1
                if ins.opcode is AssemblyOpcode.TCONST and ins.immediate == 0:
                    zeros.add(r0)
    return frozenset(r for r in zeros if defs.get(r, 0) == 1)


def _successors(block: AssemblyBlock, known: set[str]) -> list[str]:
    if not block.instructions:
        return []
    term = block.instructions[-1]
    if term.opcode is AssemblyOpcode.TJMP:
        return [lbl for lbl in term.labels[:1] if lbl in known]
    if term.opcode is AssemblyOpcode.TBR3:
        return [lbl for lbl in term.labels if lbl in known]
    return []


def _must_initialized_memories(
    function: AssemblyFunction,
    candidates: set[int],
) -> set[int]:
    if not function.blocks or not candidates:
        return set()
    known = {b.label for b in function.blocks}
    entry = function.blocks[0].label
    block_map = {b.label: b for b in function.blocks}
    succs = {b.label: _successors(b, known) for b in function.blocks}
    preds: dict[str, list[str]] = {b.label: [] for b in function.blocks}
    for src, dsts in succs.items():
        for d in dsts:
            preds[d].append(src)

    reachable: set[str] = set()
    stack = [entry]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        stack.extend(succs[cur])

    order = [b.label for b in function.blocks if b.label in reachable]
    entry_out: set[int] = set()
    for ins in block_map[entry].instructions:
        if ins.opcode is AssemblyOpcode.TSTORE and ins.memory in candidates:
            entry_out.add(ins.memory)

    init_in: dict[str, set[int]] = {lbl: set() for lbl in order}
    init_out: dict[str, set[int]] = {
        lbl: (set(entry_out) if lbl == entry else set(candidates))
        for lbl in order
    }

    changed = True
    while changed:
        changed = False
        for lbl in order:
            if lbl == entry:
                continue
            r_preds = [p for p in preds[lbl] if p in reachable]
            cur_in = set.intersection(*(init_out[p] for p in r_preds)) if r_preds else set()
            init_in[lbl] = cur_in
            cur = set(cur_in)
            for ins in block_map[lbl].instructions:
                if ins.opcode is AssemblyOpcode.TSTORE and ins.memory in candidates:
                    cur.add(ins.memory)
            if cur != init_out[lbl]:
                init_out[lbl] = cur
                changed = True

    unsafe: set[int] = set()
    for lbl in reachable:
        cur = set(init_in[lbl])
        for ins in block_map[lbl].instructions:
            if ins.opcode is AssemblyOpcode.TLOAD and ins.memory in candidates:
                if ins.memory not in cur:
                    unsafe.add(ins.memory)
            elif ins.opcode is AssemblyOpcode.TSTORE and ins.memory in candidates:
                cur.add(ins.memory)
    return candidates - unsafe


def promote_function_scalars(function: AssemblyFunction) -> AssemblyFunction:
    """Promote non-escaping scalar AssemblyMemoryObjects to AssemblyRegisters."""
    if function.external or len(function.blocks) <= 1 or not function.memory_objects:
        return function

    zeros = _const_zero_registers(function)
    escaped: set[int] = set()

    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode in {AssemblyOpcode.TADDR, AssemblyOpcode.TAGGADDR} and ins.memory is not None:
                escaped.add(ins.memory)
            elif ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None:
                if len(ins.registers) != 2 or ins.registers[0] not in zeros:
                    escaped.add(ins.memory)
            elif ins.opcode is AssemblyOpcode.TLOAD and ins.memory is not None:
                if len(ins.registers) != 2 or ins.registers[1] not in zeros:
                    escaped.add(ins.memory)

    candidates = {
        m.index
        for m in function.memory_objects
        if m.length == 1
        and m.element_type in _SCALAR_TYPES
        and m.index not in escaped
    }
    safe = _must_initialized_memories(function, candidates)
    if not safe:
        return function

    # Spill-aware depth-weighted scalar promotion:
    # Rank candidates by loop-depth weighted TLOAD/TSTORE frequency and accept
    # promotion whenever weighted hot cost (hot spill score + unpromoted scalar
    # loop accesses) improves without unbounded cold stack spill growth.
    from .allocation import analyze_allocation, block_loop_weights
    from .instruction_budget import natural_loop_block_labels
    from .peephole import optimize_post_hp_function

    loop_blocks = natural_loop_block_labels(function)
    block_weights = block_loop_weights(function, loop_blocks=loop_blocks)
    hotness: dict[int, tuple[int, int]] = {m_idx: (0, 0) for m_idx in safe}
    hot_mem_weight: dict[int, int] = {m_idx: 0 for m_idx in safe}
    for block in function.blocks:
        bw = block_weights.get(block.label, 1)
        in_loop = 1 if bw >= 10 else 0
        for ins in block.instructions:
            if ins.opcode in {AssemblyOpcode.TLOAD, AssemblyOpcode.TSTORE} and ins.memory in hotness:
                loop_cnt, total_cnt = hotness[ins.memory]
                hotness[ins.memory] = (loop_cnt + in_loop, total_cnt + 1)
                if bw >= 10:
                    hot_mem_weight[ins.memory] += bw

    if len(function.all_register_types) > 1024 or (
        len(function.all_register_types) > 512 and len(safe) > 8
    ):
        return function
    if _ENABLE_LARGE_FN_CALL_LOOP_LOCAL and len(function.all_register_types) > 256:
        from ...ir import BITWISE_INTRINSIC_SIGNATURES

        has_non_intrinsic_call = any(
            ins.opcode is AssemblyOpcode.TCALL and ins.callee not in BITWISE_INTRINSIC_SIGNATURES
            for blk in function.blocks
            for ins in blk.instructions
        )
        if has_non_intrinsic_call:
            return _promote_loop_local_scalars(function)
    base_opt = optimize_post_hp_function(function)
    base_plan = analyze_allocation(base_opt, ignore_proven_slice_lengths=True)
    base_spills = len(base_plan.stack_resident_registers)
    base_hot_spills = base_plan.hot_loop_spills
    ranked = sorted(
        safe,
        key=lambda m: (hot_mem_weight[m], hotness[m][0], hotness[m][1], -m),
        reverse=True,
    )[:32]
    total_ranked_hot_weight = sum(hot_mem_weight[m] for m in ranked)
    base_hot_cost = base_plan.hot_spill_score + total_ranked_hot_weight
    accepted: set[int] = set()
    current_fn = function
    current_spills = base_spills
    current_hot_spills = base_hot_spills
    current_hot_cost = base_hot_cost

    if len(ranked) > 1:
        batch_fn = _promote_selected_scalars(function, set(ranked))
        batch_eval = batch_fn if len(function.all_register_types) > 256 else optimize_post_hp_function(batch_fn)
        batch_plan = analyze_allocation(batch_eval, ignore_proven_slice_lengths=True)
        batch_spills = len(batch_plan.stack_resident_registers)
        batch_hot_spills = batch_plan.hot_loop_spills
        batch_hot_cost = batch_plan.hot_spill_score
        # Accept batch promotion when either hot-loop spills stay bounded or weighted
        # hot-loop cost (spill score vs eliminated scalar memory traffic) strictly drops.
        if (
            (
                batch_hot_spills <= base_hot_spills
                and (batch_hot_cost < base_hot_cost or batch_spills <= base_spills + min(4, len(ranked) // 2))
                and batch_spills <= base_spills + len(ranked) + 4
            )
            or (
                batch_hot_cost < base_hot_cost
                and batch_hot_spills <= base_hot_spills + min(4, len(ranked) // 4)
                and batch_spills <= base_spills + len(ranked) + 4
            )
        ):
            return batch_fn

        # Large functions often saturate GPRs while leaving XMM pressure low; promote
        # F64 scalars together in one batch before testing remaining hot GPR scalars.
        mem_types = {m.index: m.element_type.value for m in function.memory_objects}
        f64_ranked = [m for m in ranked if mem_types.get(m) == "f64"]
        if 1 < len(f64_ranked) < len(ranked):
            f64_set = set(f64_ranked)
            f64_fn = _promote_selected_scalars(function, f64_set)
            f64_plan = analyze_allocation(f64_fn, ignore_proven_slice_lengths=True)
            f64_spills = len(f64_plan.stack_resident_registers)
            f64_hot_spills = f64_plan.hot_loop_spills
            f64_hot_cost = f64_plan.hot_spill_score + sum(
                hot_mem_weight[m] for m in ranked if m not in f64_set
            )
            if (
                (
                    f64_hot_spills <= base_hot_spills
                    and (
                        f64_hot_cost < base_hot_cost
                        or f64_spills <= base_spills + min(4, len(f64_ranked) // 2)
                    )
                    and f64_spills <= base_spills + len(f64_ranked) + 4
                )
                or (
                    f64_hot_cost < base_hot_cost
                    and f64_hot_spills <= base_hot_spills + min(4, len(f64_ranked) // 4)
                    and f64_spills <= base_spills + len(f64_ranked) + 4
                )
            ):
                accepted = f64_set
                current_fn = f64_fn
                current_spills = f64_spills
                current_hot_spills = f64_hot_spills
                current_hot_cost = f64_hot_cost
                ranked = [m for m in ranked if m not in accepted]

    if len(function.all_register_types) > 512:
        return _promote_loop_local_if_beneficial(current_fn)
    if len(function.all_register_types) > 256:
        ranked = [m for m in ranked if hotness[m][0] > 0][:6]

    for m_idx in ranked:
        trial_set = accepted | {m_idx}
        candidate_fn = _promote_selected_scalars(function, trial_set)
        cand_plan = analyze_allocation(candidate_fn, ignore_proven_slice_lengths=True)
        cand_spills = len(cand_plan.stack_resident_registers)
        cand_hot_spills = cand_plan.hot_loop_spills
        unpromoted_weight = sum(hot_mem_weight[m] for m in ranked if m not in trial_set)
        cand_hot_cost = cand_plan.hot_spill_score + unpromoted_weight
        improves_hot_cost = cand_hot_cost < current_hot_cost and cand_spills <= current_spills + 4
        if improves_hot_cost or (
            cand_hot_spills <= current_hot_spills
            and cand_hot_cost <= current_hot_cost
            and (cand_spills <= current_spills or (hotness[m_idx][0] > 0 and cand_spills <= current_spills + 2))
        ):
            accepted = trial_set
            current_fn = candidate_fn
            current_spills = cand_spills
            current_hot_spills = cand_hot_spills
            current_hot_cost = cand_hot_cost
    return _promote_loop_local_if_beneficial(current_fn)


def _promote_loop_local_scalars(function: AssemblyFunction) -> AssemblyFunction:
    """Cache remaining scalar memories in loop-local registers within innermost call-free loops."""
    from dataclasses import replace as _replace
    from ...assembly import (
        AssemblyBlock,
        AssemblyInstruction,
        AssemblyOpcode,
        AssemblyType,
        TERMINATOR_OPCODES,
    )

    if len(function.blocks) < 3 or not function.memory_objects:
        return function

    scalar_mems = {
        m.index: m.element_type
        for m in function.memory_objects
        if m.length == 1 and m.mutable
    }
    if not scalar_mems:
        return function

    forbidden_ops = frozenset((AssemblyOpcode.TADDR, AssemblyOpcode.TAGGADDR, AssemblyOpcode.TAGGFIELDADDR))
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode in forbidden_ops and ins.memory in scalar_mems:
                scalar_mems.pop(ins.memory, None)
    if not scalar_mems:
        return function

    cur = function
    next_reg = max(cur.all_register_types, default=-1) + 1
    new_reg_types = list(cur.register_types)
    existing_labels = {b.label for b in cur.blocks}
    seq = 0
    promoted_any = False

    def _find_innermost_loops(fn: AssemblyFunction):
        blocks = fn.blocks
        n = len(blocks)
        lbl_to_idx = {b.label: i for i, b in enumerate(blocks)}
        succs: list[list[int]] = [[] for _ in range(n)]
        preds: list[list[int]] = [[] for _ in range(n)]
        for i, b in enumerate(blocks):
            if b.instructions and b.instructions[-1].opcode in TERMINATOR_OPCODES:
                for t in b.instructions[-1].labels:
                    ti = lbl_to_idx.get(t)
                    if ti is not None and ti not in succs[i]:
                        succs[i].append(ti)
                        preds[ti].append(i)
        # RPO + bitmask dominators
        visited = [False] * n
        post: list[int] = []
        stack: list[tuple[int, int]] = [(0, 0)]
        visited[0] = True
        while stack:
            node, si = stack[-1]
            s_list = succs[node]
            if si < len(s_list):
                stack[-1] = (node, si + 1)
                nxt = s_list[si]
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, 0))
            else:
                post.append(node)
                stack.pop()
        rpo = list(reversed(post))
        all_mask = (1 << n) - 1
        dom = [all_mask] * n
        dom[0] = 1
        changed = True
        while changed:
            changed = False
            for i in rpo:
                if i == 0:
                    continue
                ps = [p for p in preds[i] if visited[p]]
                if not ps:
                    continue
                m_val = all_mask
                for p in ps:
                    m_val &= dom[p]
                new_d = m_val | (1 << i)
                if new_d != dom[i]:
                    dom[i] = new_d
                    changed = True
        loops_by_hdr: dict[int, set[int]] = {}
        for tail in range(n):
            if not visited[tail]:
                continue
            for hdr in succs[tail]:
                if (dom[tail] >> hdr) & 1:
                    loop_nodes = loops_by_hdr.setdefault(hdr, {hdr})
                    if tail not in loop_nodes:
                        loop_nodes.add(tail)
                        wl = [tail]
                        while wl:
                            x = wl.pop()
                            for p in preds[x]:
                                if visited[p] and p not in loop_nodes:
                                    loop_nodes.add(p)
                                    wl.append(p)
        hdrs = set(loops_by_hdr)
        innermost: list[tuple[int, set[int]]] = []
        for hdr, nodes in loops_by_hdr.items():
            if hdr == 0:
                continue
            # Require innermost (no other loop header inside body)
            if any(oh != hdr and oh in nodes for oh in hdrs):
                continue
            # Single-entry check: no external edge entering body != hdr
            if any(p not in nodes for node in nodes if node != hdr for p in preds[node]):
                continue
            innermost.append((hdr, nodes))
        return innermost, succs, preds

    # Single pass over disjoint innermost call-free loops (appending trampolines preserves indices).
    innermost, succs, preds = _find_innermost_loops(cur)
    blocks = list(cur.blocks)
    const_zero = _const_zero_registers(cur)
    extra_blocks: list[AssemblyBlock] = []
    touched_blocks: set[int] = set()

    for hdr, nodes in innermost:
        if nodes & touched_blocks:
            continue
        if any(
            ins.opcode is AssemblyOpcode.TCALL
            for ni in nodes
            for ins in blocks[ni].instructions
        ):
            continue
        ext_preds = [p for p in preds[hdr] if p not in nodes]
        if not ext_preds:
            continue
        hdr_insns = blocks[hdr].instructions
        counts_by_mem: dict[int, tuple[int, int]] = {}
        for ni in nodes:
            for ins in blocks[ni].instructions:
                m = ins.memory
                if m not in scalar_mems:
                    continue
                op = ins.opcode
                if op is AssemblyOpcode.TLOAD and len(ins.registers) >= 2 and ins.registers[1] in const_zero:
                    ld, st = counts_by_mem.get(m, (0, 0))
                    counts_by_mem[m] = (ld + 1, st)
                elif op is AssemblyOpcode.TSTORE and len(ins.registers) >= 2 and ins.registers[0] in const_zero:
                    ld, st = counts_by_mem.get(m, (0, 0))
                    counts_by_mem[m] = (ld, st + 1)

        chosen_m: int | None = None
        for m, (ld_c, st_c) in counts_by_mem.items():
            if st_c < 1 or ld_c + st_c < 2:
                continue
            hdr_loads_first = False
            for ins in hdr_insns:
                if ins.memory == m:
                    if ins.opcode is AssemblyOpcode.TLOAD and len(ins.registers) >= 2 and ins.registers[1] in const_zero:
                        hdr_loads_first = True
                    break
            if not hdr_loads_first:
                continue
            all_valid = True
            for ni in nodes:
                for ins in blocks[ni].instructions:
                    if ins.memory == m:
                        if ins.opcode is AssemblyOpcode.TLOAD:
                            if len(ins.registers) < 2 or ins.registers[1] not in const_zero:
                                all_valid = False
                                break
                        elif ins.opcode is AssemblyOpcode.TSTORE:
                            if len(ins.registers) < 2 or ins.registers[0] not in const_zero:
                                all_valid = False
                                break
                        else:
                            all_valid = False
                            break
                if not all_valid:
                    break
            if all_valid:
                chosen_m = m
                break
        if chosen_m is None:
            continue

        # Ensure external predecessors and dedicated exits weren't already rewritten cleanly
        m_idx = chosen_m
        hdr_label = blocks[hdr].label
        r_zero = next_reg
        next_reg += 1
        r_m = next_reg
        next_reg += 1
        new_reg_types.append((r_zero, AssemblyType.I64))
        new_reg_types.append((r_m, scalar_mems[m_idx]))

        pre_label = f"__lp_pre_{seq}_{hdr_label}"
        while pre_label in existing_labels:
            seq += 1
            pre_label = f"__lp_pre_{seq}_{hdr_label}"
        existing_labels.add(pre_label)
        seq += 1

        extra_blocks.append(
            AssemblyBlock(
                label=pre_label,
                instructions=(
                    AssemblyInstruction(AssemblyOpcode.TCONST, registers=(r_zero,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TLOAD, registers=(r_m, r_zero), memory=m_idx),
                    AssemblyInstruction(AssemblyOpcode.TJMP, registers=(), labels=(hdr_label,)),
                ),
            )
        )

        for p_idx in set(ext_preds):
            pb = blocks[p_idx]
            pinsns = list(pb.instructions)
            term = pinsns[-1]
            new_labels = tuple(pre_label if lbl == hdr_label else lbl for lbl in term.labels)
            if new_labels != term.labels:
                pinsns[-1] = _replace(term, labels=new_labels)
                blocks[p_idx] = _replace(pb, instructions=tuple(pinsns))
        # Also update any exit trampoline from an earlier promoted loop targeting this header.
        for ei, eb in enumerate(extra_blocks[:-1]):
            eterm = eb.instructions[-1]
            if eterm.labels == (hdr_label,):
                e_insns = list(eb.instructions)
                e_insns[-1] = _replace(eterm, labels=(pre_label,))
                extra_blocks[ei] = _replace(eb, instructions=tuple(e_insns))

        dedicated_exits_handled: set[int] = set()
        exit_trampolines: dict[str, str] = {}
        for b_idx in nodes:
            for e_idx in succs[b_idx]:
                if e_idx in nodes:
                    continue
                e_lbl = blocks[e_idx].label
                if e_idx != 0 and e_idx not in touched_blocks and all(p in nodes for p in preds[e_idx]):
                    if e_idx not in dedicated_exits_handled:
                        dedicated_exits_handled.add(e_idx)
                        touched_blocks.add(e_idx)
                        eb = blocks[e_idx]
                        r_ez = next_reg
                        next_reg += 1
                        new_reg_types.append((r_ez, AssemblyType.I64))
                        store_insns = (
                            AssemblyInstruction(AssemblyOpcode.TCONST, registers=(r_ez,), immediate=0),
                            AssemblyInstruction(AssemblyOpcode.TSTORE, registers=(r_ez, r_m), memory=m_idx),
                        )
                        blocks[e_idx] = _replace(eb, instructions=store_insns + eb.instructions)
                elif e_lbl not in exit_trampolines:
                    tr_lbl = f"__lp_exit_{seq}_{e_lbl}"
                    while tr_lbl in existing_labels:
                        seq += 1
                        tr_lbl = f"__lp_exit_{seq}_{e_lbl}"
                    existing_labels.add(tr_lbl)
                    seq += 1
                    r_ez = next_reg
                    next_reg += 1
                    new_reg_types.append((r_ez, AssemblyType.I64))
                    exit_trampolines[e_lbl] = tr_lbl
                    extra_blocks.append(
                        AssemblyBlock(
                            label=tr_lbl,
                            instructions=(
                                AssemblyInstruction(AssemblyOpcode.TCONST, registers=(r_ez,), immediate=0),
                                AssemblyInstruction(AssemblyOpcode.TSTORE, registers=(r_ez, r_m), memory=m_idx),
                                AssemblyInstruction(AssemblyOpcode.TJMP, registers=(), labels=(e_lbl,)),
                            ),
                        )
                    )

        for b_idx in nodes:
            blk = blocks[b_idx]
            new_insns = []
            for idx_i, ins in enumerate(blk.instructions):
                if ins.memory == m_idx:
                    if ins.opcode is AssemblyOpcode.TLOAD:
                        ins = AssemblyInstruction(
                            AssemblyOpcode.TMOV,
                            registers=(ins.registers[0], r_m),
                            source=ins.source,
                        )
                    elif ins.opcode is AssemblyOpcode.TSTORE:
                        ins = AssemblyInstruction(
                            AssemblyOpcode.TMOV,
                            registers=(r_m, ins.registers[1]),
                            source=ins.source,
                        )
                if idx_i == len(blk.instructions) - 1 and exit_trampolines and ins.opcode in TERMINATOR_OPCODES:
                    new_lbls = tuple(exit_trampolines.get(lbl, lbl) for lbl in ins.labels)
                    if new_lbls != ins.labels:
                        ins = _replace(ins, labels=new_lbls)
                new_insns.append(ins)
            blocks[b_idx] = _replace(blk, instructions=tuple(new_insns))

        touched_blocks.update(nodes)
        promoted_any = True

    if not promoted_any:
        return function
    blocks.extend(extra_blocks)
    return _replace(
        cur,
        register_types=tuple(new_reg_types),
        blocks=tuple(blocks),
    )


def _promote_loop_local_if_beneficial(function: AssemblyFunction) -> AssemblyFunction:
    candidate = _promote_loop_local_scalars(function)
    if candidate is function:
        return function
    from .allocation import analyze_allocation

    base_plan = analyze_allocation(function, ignore_proven_slice_lengths=True)
    cand_plan = analyze_allocation(candidate, ignore_proven_slice_lengths=True)
    base_spills = len(base_plan.stack_resident_registers)
    cand_spills = len(cand_plan.stack_resident_registers)
    if (
        cand_spills <= base_spills
        and cand_plan.hot_loop_spills <= base_plan.hot_loop_spills
        and cand_plan.hot_spill_score <= base_plan.hot_spill_score
    ):
        return candidate
    return function


def _promote_selected_scalars(
    function: AssemblyFunction,
    selected: set[int],
) -> AssemblyFunction:
    if not selected:
        return function

    next_reg = max(function.all_register_types, default=-1) + 1
    mem_to_reg: dict[int, int] = {}
    new_reg_types = list(function.register_types)
    mem_by_idx = {m.index: m for m in function.memory_objects}

    for m_idx in sorted(selected):
        mem_to_reg[m_idx] = next_reg
        new_reg_types.append((next_reg, mem_by_idx[m_idx].element_type))
        next_reg += 1

    remaining_memories = [m for m in function.memory_objects if m.index not in selected]
    mem_remap = {m.index: i for i, m in enumerate(remaining_memories)}
    new_memories = tuple(replace(m, index=mem_remap[m.index]) for m in remaining_memories)

    new_blocks: list[AssemblyBlock] = []
    for block in function.blocks:
        new_insns: list[AssemblyInstruction] = []
        for ins in block.instructions:
            if ins.opcode is AssemblyOpcode.TSTORE and ins.memory in mem_to_reg:
                r_mem = mem_to_reg[ins.memory]
                src_reg = ins.registers[1]
                new_insns.append(
                    AssemblyInstruction(
                        opcode=AssemblyOpcode.TMOV,
                        registers=(r_mem, src_reg),
                    )
                )
                continue
            if ins.opcode is AssemblyOpcode.TLOAD and ins.memory in mem_to_reg:
                r_mem = mem_to_reg[ins.memory]
                dst_reg = ins.registers[0]
                new_insns.append(
                    AssemblyInstruction(
                        opcode=AssemblyOpcode.TMOV,
                        registers=(dst_reg, r_mem),
                    )
                )
                continue
            if ins.memory is not None and ins.memory in mem_remap:
                new_mem = mem_remap[ins.memory]
                if new_mem != ins.memory:
                    ins = replace(ins, memory=new_mem)
            new_insns.append(ins)
        new_blocks.append(replace(block, instructions=tuple(new_insns)))

    return replace(
        function,
        blocks=tuple(new_blocks),
        memory_objects=new_memories,
        register_types=tuple(new_reg_types),
    )


def promote_assembly_scalars(program: AssemblyProgram) -> AssemblyProgram:
    """Promote non-escaping scalar memory objects across all functions in program."""
    return replace(
        program,
        functions=tuple(promote_function_scalars(fn) for fn in program.functions),
    )
