"""General O1 IR loop unrolling, linear block merging, and fixed-array SROA.

Every transformation here is conservative and strictly semantics-preserving:
- Exact checked-arithmetic overflow traps are preserved (no unrolling if final
  induction increment could overflow; no folding of trapping ops).
- Exact IEEE-754 f64 evaluation order is preserved (no floating-point reassociation).
- Non-escaping fixed arrays are scalar-replaced only when every access across the
  entire function uses a statically proven in-bounds constant index, preserving
  immutability flags on every split element.
"""

from __future__ import annotations

from dataclasses import replace

from .cfg import ControlFlowGraph, remove_unreachable_blocks_cfg
from .ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IROpcode,
    IRRegister,
    IRType,
)
from .numeric import I64_MAX, I64_MIN
from .ssa_optimizer.loops import discover_loop_info

_SROA_SCALAR_TYPES = frozenset({
    IRType.TRIT,
    IRType.TRYTE,
    IRType.I64,
    IRType.F64,
})


def _collect_single_def_constants(function: IRFunction) -> dict[int, int]:
    """Return single-definition integer constants (including MOVE aliases)."""
    defs: dict[int, int] = {}
    const_raw: dict[int, int] = {}
    moves: dict[int, int] = {}
    for block in function.blocks:
        for ins in block.instructions:
            for reg in ins.results:
                defs[reg] = defs.get(reg, 0) + 1
            if ins.result is None:
                continue
            if (
                ins.opcode is IROpcode.CONST
                and isinstance(ins.immediate, int)
                and not isinstance(ins.immediate, bool)
            ):
                const_raw[ins.result] = ins.immediate
            elif ins.opcode is IROpcode.MOVE and len(ins.operands) == 1:
                moves[ins.result] = ins.operands[0]

    single = {r for r, c in defs.items() if c == 1}
    resolved: dict[int, int] = {r: v for r, v in const_raw.items() if r in single}
    changed = True
    while changed:
        changed = False
        for dst, src in moves.items():
            if dst in single and dst not in resolved and src in resolved:
                resolved[dst] = resolved[src]
                changed = True
    return resolved


def _resolve_block_constants(
    block: IRBasicBlock,
    global_consts: dict[int, int],
) -> list[dict[int, int]]:
    """Return per-instruction visible integer constant maps inside ``block``."""
    cur = dict(global_consts)
    snapshots: list[dict[int, int]] = []
    for ins in block.instructions:
        snapshots.append(dict(cur))
        if ins.result is not None:
            if (
                ins.opcode is IROpcode.CONST
                and isinstance(ins.immediate, int)
                and not isinstance(ins.immediate, bool)
            ):
                cur[ins.result] = ins.immediate
            elif ins.opcode is IROpcode.MOVE and len(ins.operands) == 1 and ins.operands[0] in cur:
                cur[ins.result] = cur[ins.operands[0]]
            else:
                cur.pop(ins.result, None)
    return snapshots


def _last_const_store_to_mem(
    block: IRBasicBlock,
    mem_idx: int,
    global_consts: dict[int, int],
) -> tuple[bool, int | None]:
    """Return (saw_store, const_value_or_None) for the last STORE to ``mem_idx`` in ``block``."""
    cur = dict(global_consts)
    saw_store = False
    last_val: int | None = None
    for ins in block.instructions:
        if ins.opcode is IROpcode.STORE and ins.memory == mem_idx and len(ins.operands) == 2:
            saw_store = True
            idx_val = cur.get(ins.operands[0])
            val = cur.get(ins.operands[1])
            last_val = val if idx_val == 0 else None
        if ins.result is not None:
            if (
                ins.opcode is IROpcode.CONST
                and isinstance(ins.immediate, int)
                and not isinstance(ins.immediate, bool)
            ):
                cur[ins.result] = ins.immediate
            elif ins.opcode is IROpcode.MOVE and len(ins.operands) == 1 and ins.operands[0] in cur:
                cur[ins.result] = cur[ins.operands[0]]
            else:
                cur.pop(ins.result, None)
    return saw_store, last_val


def _rewrite_inst_regs(ins: IRInstruction, reg_map: dict[int, int]) -> IRInstruction:
    new_result = reg_map.get(ins.result, ins.result) if ins.result is not None else None
    new_results = tuple(reg_map.get(r, r) for r in ins.results)
    new_operands = tuple(reg_map.get(r, r) for r in ins.operands)
    if (
        new_result == ins.result
        and new_results == ins.results
        and new_operands == ins.operands
    ):
        return ins
    return replace(
        ins,
        result=new_result,
        results=new_results,
        operands=new_operands,
    )


def unroll_small_constant_loops(
    function: IRFunction,
    *,
    max_trips: int = 10,
    max_unrolled_insns: int = 600,
) -> IRFunction:
    """Fully unroll small canonical counted loops with constant bounds and positive stride."""
    if (
        function.external
        or len(function.result_types) > 1
        or len(function.blocks) < 2
        or not function.memory_objects
    ):
        return function

    cur_fn = function
    for _ in range(16):
        unrolled = _unroll_one_small_loop(
            cur_fn,
            max_trips=max_trips,
            max_unrolled_insns=max_unrolled_insns,
        )
        if unrolled is cur_fn:
            break
        cur_fn = remove_unreachable_blocks_cfg(unrolled)
    return cur_fn


def _unroll_one_small_loop(
    function: IRFunction,
    *,
    max_trips: int,
    max_unrolled_insns: int,
) -> IRFunction:
    loops = discover_loop_info(function)
    if not loops:
        return function

    block_map = {b.name: b for b in function.blocks}
    mem_by_idx = {m.index: m for m in function.memory_objects}
    reg_by_idx = {r.index: r for r in function.registers}
    cfg = ControlFlowGraph.build(function)
    global_consts = _collect_single_def_constants(function)

    escaped_mems: set[int] = set()
    for block in function.blocks:
        for ins in block.instructions:
            if (
                ins.opcode
                in {
                    IROpcode.ADDRESS_OF,
                    IROpcode.AGGREGATE_ADDRESS_OF,
                    IROpcode.AGGREGATE_FIELD_LOAD,
                    IROpcode.AGGREGATE_FIELD_ADDRESS,
                }
                and ins.memory is not None
            ):
                escaped_mems.add(ins.memory)

    for loop in loops:
        if not (2 <= len(loop.blocks) <= 40) or len(loop.backedges) != 1 or not loop.preheaders:
            continue
        header_name = loop.header
        header = block_map.get(header_name)
        if header is None or len(header.instructions) < 2:
            continue
        br = header.instructions[-1]
        cmp_ins = header.instructions[-2]
        if br.opcode is not IROpcode.BRANCH3 or len(br.operands) != 1 or len(br.targets) != 3:
            continue
        if cmp_ins.result != br.operands[0] or len(cmp_ins.operands) != 2:
            continue

        rel_code: int | None = None
        if cmp_ins.opcode is IROpcode.RELATE and cmp_ins.immediate in (2, 3):
            rel_code = cmp_ins.immediate
        elif cmp_ins.opcode is IROpcode.COMPARE:
            rel_code = 2  # body on negative (<)
        else:
            continue

        body_name, exit0_name, exit1_name = br.targets
        if body_name not in loop.blocks or body_name == header_name:
            continue
        if exit0_name in loop.blocks or exit1_name in loop.blocks:
            continue
        if cfg.nodes[body_name].predecessors != {header_name}:
            continue
        body = block_map.get(body_name)
        if body is None or not body.instructions:
            continue

        # Identify the unique backedge latch block
        raw_edge = next(iter(loop.backedges))
        latch_name = raw_edge[0] if isinstance(raw_edge, tuple) else raw_edge
        latch_block = block_map.get(latch_name)
        if (
            latch_block is None
            or latch_name not in loop.blocks
            or latch_name == header_name
            or not latch_block.instructions
            or latch_block.instructions[-1].opcode is not IROpcode.JUMP
            or latch_block.instructions[-1].targets != (header_name,)
        ):
            continue

        # Verify header is pure except for loading iv_mem[0]
        header_snaps = _resolve_block_constants(header, global_consts)
        iv_load_reg = cmp_ins.operands[0]
        bound_reg = cmp_ins.operands[1]
        bound_val = header_snaps[-2].get(bound_reg)
        if bound_val is None:
            continue

        iv_mem: int | None = None
        header_ok = True
        for h_idx, h_ins in enumerate(header.instructions[:-2]):
            if h_ins.opcode in {IROpcode.CONST, IROpcode.MOVE}:
                continue
            if (
                h_ins.opcode is IROpcode.LOAD
                and h_ins.result == iv_load_reg
                and h_ins.memory is not None
                and len(h_ins.operands) == 1
                and header_snaps[h_idx].get(h_ins.operands[0]) == 0
            ):
                iv_mem = h_ins.memory
                continue
            header_ok = False
            break
        if not header_ok or iv_mem is None or iv_mem in escaped_mems:
            continue
        mem_obj = mem_by_idx.get(iv_mem)
        if (
            mem_obj is None
            or mem_obj.length != 1
            or not mem_obj.mutable
            or mem_obj.element_type not in {IRType.TRYTE, IRType.I64}
        ):
            continue

        # Confirm every outside predecessor of header initializes iv_mem to the same constant S
        init_vals: set[int] = set()
        init_ok = True
        for pre in loop.preheaders:
            pre_blk = block_map.get(pre)
            if pre_blk is None:
                init_ok = False
                break
            saw, val = _last_const_store_to_mem(pre_blk, iv_mem, global_consts)
            if not saw or val is None:
                init_ok = False
                break
            init_vals.add(val)
        if not init_ok or len(init_vals) != 1:
            continue
        start_val = next(iter(init_vals))

        # Check whether this is a simple linear (2- or 3-block) loop or an acyclic multi-block body
        body_set = set(loop.blocks) - {header_name}
        is_linear = False
        body_core: list[IRInstruction] = []
        step_block: IRBasicBlock | None = None
        if len(loop.blocks) == 2:
            is_linear = True
            body_core = list(body.instructions[:-1])
        elif len(loop.blocks) == 3 and body.instructions[-1].opcode is IROpcode.JUMP and len(body.instructions[-1].targets) == 1:
            step_name = body.instructions[-1].targets[0]
            if (
                step_name == latch_name
                and step_name != body_name
                and cfg.nodes[step_name].predecessors == {body_name}
            ):
                is_linear = True
                step_block = latch_block
                body_core = list(body.instructions[:-1]) + list(latch_block.instructions[:-1])

        if is_linear:
            # Verify body_core has no calls/control-flow and updates iv_mem exactly once by +const_step
            body_ok = True
            iv_store_pos: int | None = None
            iv_store_ins: IRInstruction | None = None
            iv_loads_after_store = False
            body_def_regs: set[int] = set()
            local_defs: dict[int, IRInstruction] = {}
            local_consts = dict(global_consts)
            for idx, ins in enumerate(body_core):
                if ins.opcode in {
                    IROpcode.CALL,
                    IROpcode.JUMP,
                    IROpcode.BRANCH3,
                    IROpcode.RETURN,
                }:
                    body_ok = False
                    break
                for r in ins.results:
                    body_def_regs.add(r)
                if ins.result is not None:
                    local_defs[ins.result] = ins
                    if (
                        ins.opcode is IROpcode.CONST
                        and isinstance(ins.immediate, int)
                        and not isinstance(ins.immediate, bool)
                    ):
                        local_consts[ins.result] = ins.immediate
                    elif ins.opcode is IROpcode.MOVE and len(ins.operands) == 1 and ins.operands[0] in local_consts:
                        local_consts[ins.result] = local_consts[ins.operands[0]]
                    else:
                        local_consts.pop(ins.result, None)
                if ins.opcode is IROpcode.STORE and ins.memory == iv_mem:
                    if iv_store_pos is not None or len(ins.operands) != 2 or local_consts.get(ins.operands[0]) != 0:
                        body_ok = False
                        break
                    iv_store_pos = idx
                    iv_store_ins = ins
                elif ins.opcode is IROpcode.LOAD and ins.memory == iv_mem and iv_store_pos is not None:
                    iv_loads_after_store = True
                    break
            if not body_ok or iv_store_ins is None or iv_loads_after_store:
                continue

            upd_ins = local_defs.get(iv_store_ins.operands[1])
            if upd_ins is None or upd_ins.opcode is not IROpcode.ADD or len(upd_ins.operands) != 2:
                continue
            lhs_r, rhs_r = upd_ins.operands
            lhs_def = local_defs.get(lhs_r)
            rhs_def = local_defs.get(rhs_r)
            step_val: int | None = None
            if (
                lhs_def is not None
                and lhs_def.opcode is IROpcode.LOAD
                and lhs_def.memory == iv_mem
                and rhs_r in local_consts
            ):
                step_val = local_consts[rhs_r]
            elif (
                rhs_def is not None
                and rhs_def.opcode is IROpcode.LOAD
                and rhs_def.memory == iv_mem
                and lhs_r in local_consts
            ):
                step_val = local_consts[lhs_r]
            if step_val is None or step_val <= 0:
                continue

            if rel_code == 2:
                trips = 0 if start_val >= bound_val else (bound_val - start_val + step_val - 1) // step_val
            else:
                trips = 0 if start_val > bound_val else (bound_val - start_val + step_val) // step_val
            if not (1 <= trips <= max_trips):
                continue
            if trips * len(body_core) > max_unrolled_insns:
                continue
            final_iv = start_val + trips * step_val
            if mem_obj.element_type is IRType.TRYTE:
                if not (-364 <= start_val <= 364 and -364 <= final_iv <= 364):
                    continue
            else:
                if not (I64_MIN <= start_val <= I64_MAX and I64_MIN <= final_iv <= I64_MAX):
                    continue

            if cmp_ins.opcode is IROpcode.COMPARE:
                exit_target = exit0_name if final_iv == bound_val else exit1_name
            else:
                exit_target = exit0_name

            loop_defined: set[int] = set()
            for bname in loop.blocks:
                for ins in block_map[bname].instructions:
                    loop_defined.update(ins.results)
            used_outside = False
            for blk in function.blocks:
                if blk.name in loop.blocks:
                    continue
                for ins in blk.instructions:
                    if any(op in loop_defined for op in ins.operands):
                        used_outside = True
                        break
                if used_outside:
                    break
            if used_outside:
                continue

            next_reg = (max((r.index for r in function.registers), default=-1) + 1)
            extra_regs: list[IRRegister] = []
            unrolled_insns: list[IRInstruction] = []
            ordered_body_defs = sorted(body_def_regs)
            for _t in range(trips):
                reg_map: dict[int, int] = {}
                for old_r in ordered_body_defs:
                    orig = reg_by_idx[old_r]
                    new_r = next_reg
                    next_reg += 1
                    reg_map[old_r] = new_r
                    extra_regs.append(
                        IRRegister(
                            index=new_r,
                            type=orig.type,
                            location=orig.location,
                            reference_target=orig.reference_target,
                            reference_mutable=orig.reference_mutable,
                            reference_is_slice=orig.reference_is_slice,
                            slice_length_register=orig.slice_length_register,
                            reference_aggregate=orig.reference_aggregate,
                        )
                    )
                for ins in body_core:
                    unrolled_insns.append(_rewrite_inst_regs(ins, reg_map))

            unrolled_insns.append(
                IRInstruction(
                    IROpcode.JUMP,
                    targets=(exit_target,),
                    location=br.location,
                )
            )

            drop_blocks = {body_name}
            if step_block is not None:
                drop_blocks.add(step_block.name)

            new_blocks: list[IRBasicBlock] = []
            for blk in function.blocks:
                if blk.name in drop_blocks:
                    continue
                if blk.name == header_name:
                    new_blocks.append(replace(blk, instructions=tuple(unrolled_insns)))
                else:
                    new_blocks.append(blk)

            defined_regs = {p.register for p in function.parameters}
            for blk in new_blocks:
                for ins in blk.instructions:
                    defined_regs.update(ins.results)
            all_regs = tuple(
                r for r in (*function.registers, *extra_regs) if r.index in defined_regs
            )
            return replace(
                function,
                registers=all_regs,
                blocks=tuple(new_blocks),
            )

        # Multi-block acyclic body (e.g. for/while containing if/elif/and/or/not):
        # verify single entry (body_name), single exit backedge (latch_name -> header),
        # no calls/returns, acyclic DAG, and single IV increment inside latch_block.
        dag_ok = True
        dag_succs: dict[str, list[str]] = {}
        dag_preds: dict[str, list[str]] = {bname: [] for bname in body_set}
        body_blocks_ordered = [b for b in function.blocks if b.name in body_set]
        body_def_regs = set()
        total_body_insns = 0
        for b in body_blocks_ordered:
            total_body_insns += len(b.instructions)
            if not b.instructions:
                dag_ok = False
                break
            outside_preds = cfg.nodes[b.name].predecessors - body_set
            if b.name == body_name:
                if outside_preds != {header_name}:
                    dag_ok = False
                    break
            elif outside_preds:
                dag_ok = False
                break
            for ins in b.instructions:
                if ins.opcode in {IROpcode.CALL, IROpcode.RETURN}:
                    dag_ok = False
                    break
                if ins.opcode is IROpcode.STORE and ins.memory == iv_mem and b.name != latch_name:
                    dag_ok = False
                    break
                body_def_regs.update(ins.results)
            if not dag_ok:
                break
            term = b.instructions[-1]
            if b.name == latch_name:
                dag_succs[b.name] = []
                continue
            if term.opcode not in {IROpcode.JUMP, IROpcode.BRANCH3} or not term.targets:
                dag_ok = False
                break
            if any(t not in body_set for t in term.targets):
                dag_ok = False
                break
            succs = list(dict.fromkeys(term.targets))
            dag_succs[b.name] = succs
            for s in succs:
                dag_preds[s].append(b.name)
        if not dag_ok:
            continue

        # Verify body_set is acyclic and every node reaches latch_name
        indeg = {bname: len(dag_preds[bname]) for bname in body_set}
        ready = [bname for bname, d in indeg.items() if d == 0]
        topo_count = 0
        while ready:
            u = ready.pop()
            topo_count += 1
            for s in dag_succs[u]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    ready.append(s)
        if topo_count != len(body_set):
            continue

        # Verify latch_block updates iv_mem exactly once by +const_step
        latch_core = list(latch_block.instructions[:-1])
        latch_ok = True
        iv_store_pos = None
        iv_store_ins = None
        iv_loads_after_store = False
        latch_defs: dict[int, IRInstruction] = {}
        latch_consts = dict(global_consts)
        for idx, ins in enumerate(latch_core):
            if ins.result is not None:
                latch_defs[ins.result] = ins
                if (
                    ins.opcode is IROpcode.CONST
                    and isinstance(ins.immediate, int)
                    and not isinstance(ins.immediate, bool)
                ):
                    latch_consts[ins.result] = ins.immediate
                elif ins.opcode is IROpcode.MOVE and len(ins.operands) == 1 and ins.operands[0] in latch_consts:
                    latch_consts[ins.result] = latch_consts[ins.operands[0]]
                else:
                    latch_consts.pop(ins.result, None)
            if ins.opcode is IROpcode.STORE and ins.memory == iv_mem:
                if iv_store_pos is not None or len(ins.operands) != 2 or latch_consts.get(ins.operands[0]) != 0:
                    latch_ok = False
                    break
                iv_store_pos = idx
                iv_store_ins = ins
            elif ins.opcode is IROpcode.LOAD and ins.memory == iv_mem and iv_store_pos is not None:
                iv_loads_after_store = True
                break
        if not latch_ok or iv_store_ins is None or iv_loads_after_store:
            continue

        upd_ins = latch_defs.get(iv_store_ins.operands[1])
        if upd_ins is None or upd_ins.opcode is not IROpcode.ADD or len(upd_ins.operands) != 2:
            continue
        lhs_r, rhs_r = upd_ins.operands
        lhs_def = latch_defs.get(lhs_r)
        rhs_def = latch_defs.get(rhs_r)
        step_val = None
        if (
            lhs_def is not None
            and lhs_def.opcode is IROpcode.LOAD
            and lhs_def.memory == iv_mem
            and rhs_r in latch_consts
        ):
            step_val = latch_consts[rhs_r]
        elif (
            rhs_def is not None
            and rhs_def.opcode is IROpcode.LOAD
            and rhs_def.memory == iv_mem
            and lhs_r in latch_consts
        ):
            step_val = latch_consts[lhs_r]
        if step_val is None or step_val <= 0:
            continue

        if rel_code == 2:
            trips = 0 if start_val >= bound_val else (bound_val - start_val + step_val - 1) // step_val
        else:
            trips = 0 if start_val > bound_val else (bound_val - start_val + step_val) // step_val
        if not (1 <= trips <= max_trips):
            continue
        if trips * total_body_insns > max_unrolled_insns:
            continue
        final_iv = start_val + trips * step_val
        if mem_obj.element_type is IRType.TRYTE:
            if not (-364 <= start_val <= 364 and -364 <= final_iv <= 364):
                continue
        else:
            if not (I64_MIN <= start_val <= I64_MAX and I64_MIN <= final_iv <= I64_MAX):
                continue

        if cmp_ins.opcode is IROpcode.COMPARE:
            exit_target = exit0_name if final_iv == bound_val else exit1_name
        else:
            exit_target = exit0_name

        loop_defined = set()
        for bname in loop.blocks:
            for ins in block_map[bname].instructions:
                loop_defined.update(ins.results)
        used_outside = False
        for blk in function.blocks:
            if blk.name in loop.blocks:
                continue
            for ins in blk.instructions:
                if any(op in loop_defined for op in ins.operands):
                    used_outside = True
                    break
            if used_outside:
                break
        if used_outside:
            continue

        # Clone the multi-block body DAG `trips` times with unique block names and registers
        next_reg = (max((r.index for r in function.registers), default=-1) + 1)
        existing_names = {b.name for b in function.blocks}
        extra_regs = []
        cloned_blocks: list[IRBasicBlock] = []
        ordered_body_defs = sorted(body_def_regs)

        def _clone_block_name(orig: str, trip_idx: int) -> str:
            cand = f"{orig}__u{trip_idx}"
            suffix = 0
            while cand in existing_names:
                suffix += 1
                cand = f"{orig}__u{trip_idx}_{suffix}"
            return cand

        trip_name_maps: list[dict[str, str]] = []
        for t in range(trips):
            nmap: dict[str, str] = {}
            for b in body_blocks_ordered:
                cname = _clone_block_name(b.name, t)
                existing_names.add(cname)
                nmap[b.name] = cname
            trip_name_maps.append(nmap)

        for t in range(trips):
            iv_val = start_val + t * step_val
            next_iv_val = iv_val + step_val
            reg_map: dict[int, int] = {}
            for old_r in ordered_body_defs:
                orig = reg_by_idx[old_r]
                new_r = next_reg
                next_reg += 1
                reg_map[old_r] = new_r
                extra_regs.append(
                    IRRegister(
                        index=new_r,
                        type=orig.type,
                        location=orig.location,
                        reference_target=orig.reference_target,
                        reference_mutable=orig.reference_mutable,
                        reference_is_slice=orig.reference_is_slice,
                        slice_length_register=orig.slice_length_register,
                        reference_aggregate=orig.reference_aggregate,
                    )
                )
            nmap = trip_name_maps[t]
            next_entry = trip_name_maps[t + 1][body_name] if t + 1 < trips else exit_target
            for b in body_blocks_ordered:
                new_insns: list[IRInstruction] = []
                for idx, ins in enumerate(b.instructions):
                    rw = _rewrite_inst_regs(ins, reg_map)
                    if (
                        rw.opcode is IROpcode.LOAD
                        and rw.memory == iv_mem
                        and rw.result is not None
                    ):
                        # Induction variable has an exact known constant value during iteration t
                        rw = IRInstruction(
                            IROpcode.CONST,
                            result=rw.result,
                            immediate=iv_val,
                            location=rw.location,
                        )
                    elif (
                        b.name == latch_name
                        and rw.opcode is IROpcode.ADD
                        and ins is upd_ins
                        and rw.result is not None
                    ):
                        rw = IRInstruction(
                            IROpcode.CONST,
                            result=rw.result,
                            immediate=next_iv_val,
                            location=rw.location,
                        )
                    elif idx == len(b.instructions) - 1 and rw.opcode in {IROpcode.JUMP, IROpcode.BRANCH3}:
                        if b.name == latch_name:
                            rw = replace(rw, targets=(next_entry,))
                        else:
                            rw = replace(rw, targets=tuple(nmap.get(tgt, tgt) for tgt in rw.targets))
                    new_insns.append(rw)
                cloned_blocks.append(
                    IRBasicBlock(
                        name=nmap[b.name],
                        instructions=tuple(new_insns),
                        location=b.location,
                    )
                )

        new_blocks = []
        for blk in function.blocks:
            if blk.name in body_set:
                continue
            if blk.name == header_name:
                new_blocks.append(
                    replace(
                        blk,
                        instructions=(
                            IRInstruction(
                                IROpcode.JUMP,
                                targets=(trip_name_maps[0][body_name],),
                                location=br.location,
                            ),
                        ),
                    )
                )
                new_blocks.extend(cloned_blocks)
            else:
                new_blocks.append(blk)

        defined_regs = {p.register for p in function.parameters}
        for blk in new_blocks:
            for ins in blk.instructions:
                defined_regs.update(ins.results)
        all_regs = tuple(
            r for r in (*function.registers, *extra_regs) if r.index in defined_regs
        )
        return replace(
            function,
            registers=all_regs,
            blocks=tuple(new_blocks),
        )

    return function


def merge_linear_blocks(function: IRFunction) -> IRFunction:
    """Merge ``A -> B`` when A ends with ``JUMP B`` and B has A as its sole predecessor."""
    if function.external or len(function.blocks) < 2:
        return function

    blocks = list(function.blocks)
    changed = True
    while changed:
        changed = False
        preds: dict[str, set[str]] = {b.name: set() for b in blocks}
        for b in blocks:
            if not b.instructions:
                continue
            term = b.instructions[-1]
            if term.opcode in {IROpcode.JUMP, IROpcode.BRANCH3}:
                for tgt in term.targets:
                    if tgt in preds:
                        preds[tgt].add(b.name)
        block_idx = {b.name: i for i, b in enumerate(blocks)}
        for i, blk in enumerate(blocks):
            if not blk.instructions:
                continue
            if blk.name == "entry" and len(blk.instructions) == 1:
                continue
            term = blk.instructions[-1]
            if term.opcode is not IROpcode.JUMP or len(term.targets) != 1:
                continue
            tgt = term.targets[0]
            if tgt == "entry" or tgt == blk.name or tgt not in block_idx:
                continue
            if preds.get(tgt) != {blk.name}:
                continue
            tgt_blk = blocks[block_idx[tgt]]
            merged = replace(
                blk,
                instructions=blk.instructions[:-1] + tgt_blk.instructions,
            )
            blocks[i] = merged
            blocks.pop(block_idx[tgt])
            changed = True
            break
    if len(blocks) == len(function.blocks):
        return function
    return replace(function, blocks=tuple(blocks))


def scalar_replace_fixed_arrays(
    function: IRFunction,
    *,
    max_array_len: int = 16,
) -> IRFunction:
    """Split non-escaping fixed arrays accessed solely at constant in-bounds indices into scalars."""
    if (
        function.external
        or len(function.result_types) > 1
        or not function.blocks
        or not function.memory_objects
    ):
        return function

    mem_by_idx = {m.index: m for m in function.memory_objects}
    global_consts = _collect_single_def_constants(function)
    escaped: set[int] = set()
    invalid_array: set[int] = set()
    access_index: dict[tuple[str, int], int] = {}

    for block in function.blocks:
        snaps = _resolve_block_constants(block, global_consts)
        for idx, ins in enumerate(block.instructions):
            if (
                ins.opcode
                in {
                    IROpcode.ADDRESS_OF,
                    IROpcode.AGGREGATE_ADDRESS_OF,
                    IROpcode.AGGREGATE_FIELD_LOAD,
                    IROpcode.AGGREGATE_FIELD_ADDRESS,
                }
                and ins.memory is not None
            ):
                escaped.add(ins.memory)
            elif ins.opcode is IROpcode.LOAD and ins.memory is not None:
                mem = mem_by_idx.get(ins.memory)
                if mem is None or mem.length <= 1:
                    continue
                k = snaps[idx].get(ins.operands[0]) if ins.operands else None
                if k is None or not (0 <= k < mem.length):
                    invalid_array.add(ins.memory)
                else:
                    access_index[(block.name, idx)] = k
            elif ins.opcode is IROpcode.STORE and ins.memory is not None:
                mem = mem_by_idx.get(ins.memory)
                if mem is None or mem.length <= 1:
                    continue
                k = snaps[idx].get(ins.operands[0]) if len(ins.operands) == 2 else None
                if k is None or not (0 <= k < mem.length):
                    invalid_array.add(ins.memory)
                else:
                    access_index[(block.name, idx)] = k

    split_targets = [
        m
        for m in function.memory_objects
        if 1 < m.length <= max_array_len
        and m.element_type in _SROA_SCALAR_TYPES
        and m.index not in escaped
        and m.index not in invalid_array
    ]
    if not split_targets:
        return function

    split_set = {m.index for m in split_targets}
    new_memories: list[IRMemoryObject] = []
    old_to_new: dict[int, int] = {}
    split_map: dict[tuple[int, int], int] = {}

    for mem in function.memory_objects:
        if mem.index in split_set:
            for elem_k in range(mem.length):
                new_idx = len(new_memories)
                split_map[(mem.index, elem_k)] = new_idx
                new_memories.append(
                    IRMemoryObject(
                        index=new_idx,
                        element_type=mem.element_type,
                        length=1,
                        mutable=mem.mutable,
                        location=mem.location,
                    )
                )
        else:
            new_idx = len(new_memories)
            old_to_new[mem.index] = new_idx
            new_memories.append(replace(mem, index=new_idx))

    # Allocate a single dominating TRYTE constant-0 register in entry for scalar accesses
    zero_reg = max((r.index for r in function.registers), default=-1) + 1
    entry_loc = function.blocks[0].location
    zero_reg_decl = IRRegister(index=zero_reg, type=IRType.TRYTE, location=entry_loc)
    zero_const_ins = IRInstruction(
        IROpcode.CONST,
        result=zero_reg,
        immediate=0,
        location=entry_loc,
    )

    new_blocks: list[IRBasicBlock] = []
    for blk_pos, block in enumerate(function.blocks):
        new_insns: list[IRInstruction] = [zero_const_ins] if blk_pos == 0 else []
        for idx, ins in enumerate(block.instructions):
            if ins.memory is not None:
                if ins.memory in split_set:
                    elem_k = access_index[(block.name, idx)]
                    target_mem = split_map[(ins.memory, elem_k)]
                    if ins.opcode is IROpcode.LOAD:
                        ins = replace(ins, memory=target_mem, operands=(zero_reg,))
                    elif ins.opcode is IROpcode.STORE:
                        ins = replace(ins, memory=target_mem, operands=(zero_reg, ins.operands[1]))
                else:
                    target_mem = old_to_new[ins.memory]
                    if target_mem != ins.memory:
                        ins = replace(ins, memory=target_mem)
            new_insns.append(ins)
        new_blocks.append(replace(block, instructions=tuple(new_insns)))

    return replace(
        function,
        registers=(*function.registers, zero_reg_decl),
        memory_objects=tuple(new_memories),
        blocks=tuple(new_blocks),
    )
