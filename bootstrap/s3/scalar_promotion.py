"""IR-level Scalar Promotion (Mini-SROA / single-def & block-local mem2reg) for O1."""

from __future__ import annotations

from dataclasses import replace

from .cfg import ControlFlowGraph
from .dominance import DominatorTree
from .ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IROpcode,
    IRType,
)

_SCALAR_TYPES = frozenset({IRType.TRIT, IRType.TRYTE, IRType.I64, IRType.F64})


def _const_zero_registers(function: IRFunction) -> frozenset[int]:
    defs: dict[int, int] = {}
    zeros: set[int] = set()
    for block in function.blocks:
        for ins in block.instructions:
            for r in ins.results:
                defs[r] = defs.get(r, 0) + 1
            if ins.opcode is IROpcode.CONST and ins.immediate == 0 and ins.result is not None:
                zeros.add(ins.result)
    return frozenset(r for r in zeros if defs.get(r, 0) == 1)


def _must_initialized_memories(
    function: IRFunction,
    cfg: ControlFlowGraph,
    candidates: set[int],
) -> set[int]:
    if not function.blocks or not candidates:
        return set()
    entry = function.blocks[0].name
    block_by_name = {b.name: b for b in function.blocks}
    reachable_set: set[str] = {entry}
    queue = [entry]
    while queue:
        curr = queue.pop()
        for succ in cfg.nodes[curr].successors:
            if succ in cfg.nodes and succ not in reachable_set:
                reachable_set.add(succ)
                queue.append(succ)
    reachable_order = [b.name for b in function.blocks if b.name in reachable_set]

    entry_out: set[int] = set()
    for ins in block_by_name[entry].instructions:
        if ins.opcode is IROpcode.STORE and ins.memory in candidates:
            entry_out.add(ins.memory)

    init_in: dict[str, set[int]] = {name: set() for name in reachable_order}
    init_out: dict[str, set[int]] = {
        name: (set(entry_out) if name == entry else set(candidates))
        for name in reachable_order
    }

    non_entry = [name for name in reachable_order if name != entry]
    changed = True
    while changed:
        changed = False
        for name in non_entry:
            preds = [p for p in cfg.nodes[name].predecessors if p in reachable_set]
            cur_in = set.intersection(*(init_out[p] for p in preds)) if preds else set()
            init_in[name] = cur_in
            cur = set(cur_in)
            for ins in block_by_name[name].instructions:
                if ins.opcode is IROpcode.STORE and ins.memory in candidates:
                    cur.add(ins.memory)
            if cur != init_out[name]:
                init_out[name] = cur
                changed = True

    unsafe: set[int] = set()
    for name in reachable_order:
        cur = set(init_in[name])
        for ins in block_by_name[name].instructions:
            if ins.opcode is IROpcode.LOAD and ins.memory in candidates:
                if ins.memory not in cur:
                    unsafe.add(ins.memory)
            elif ins.opcode is IROpcode.STORE and ins.memory in candidates:
                cur.add(ins.memory)
    return candidates - unsafe


def promote_scalar_memory_ir(
    function: IRFunction,
    *,
    allow_partial_block_forward: bool = False,
) -> IRFunction:
    """Promote non-escaping scalar IRMemoryObjects with unique reaching stores to IR registers."""
    if function.external or not function.blocks or not function.memory_objects:
        return function

    zeros = _const_zero_registers(function)
    escaped: set[int] = set()
    stores_by_mem: dict[int, list[tuple[str, int, int]]] = {}
    loads_by_mem: dict[int, list[tuple[str, int, int]]] = {}

    for block in function.blocks:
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
            elif ins.opcode is IROpcode.STORE and ins.memory is not None:
                if len(ins.operands) != 2 or ins.operands[0] not in zeros:
                    escaped.add(ins.memory)
                else:
                    stores_by_mem.setdefault(ins.memory, []).append((block.name, idx, ins.operands[1]))
            elif ins.opcode is IROpcode.LOAD and ins.memory is not None:
                if len(ins.operands) != 1 or ins.operands[0] not in zeros or ins.result is None:
                    escaped.add(ins.memory)
                else:
                    loads_by_mem.setdefault(ins.memory, []).append((block.name, idx, ins.result))

    candidates = {
        m.index
        for m in function.memory_objects
        if m.length == 1
        and m.element_type in _SCALAR_TYPES
        and m.index not in escaped
    }
    if not candidates:
        return function

    cfg = ControlFlowGraph.build(function)
    dom = DominatorTree.build(cfg)
    safe_init = _must_initialized_memories(function, cfg, candidates)
    if not safe_init:
        return function

    # Promote:
    # 1) Single-store memories (every load dominated by that single store)
    # 2) Multi-store memories where every load is preceded in the same block by a store
    #    with no intervening store in another block reaching it (or block-local forwarding).
    promoted_loads: dict[tuple[str, int], int] = {}
    dead_stores: set[tuple[str, int]] = set()
    fully_promoted_mems: set[int] = set()
    mem_by_idx = {m.index: m for m in function.memory_objects}

    for m_idx in sorted(safe_init):
        stores = stores_by_mem.get(m_idx, [])
        loads = loads_by_mem.get(m_idx, [])
        if not mem_by_idx[m_idx].mutable and len(stores) > 1:
            continue
        if not loads:
            fully_promoted_mems.add(m_idx)
            for bname, sidx, _ in stores:
                dead_stores.add((bname, sidx))
            continue

        if len(stores) == 1:
            sb, si, sval = stores[0]
            all_dom = all(
                (lb == sb and li > si) or (lb != sb and dom.dominates(sb, lb))
                for lb, li, _ in loads
            )
            if all_dom:
                for lb, li, _ in loads:
                    promoted_loads[(lb, li)] = sval
                dead_stores.add((sb, si))
                fully_promoted_mems.add(m_idx)
                continue

        # Block-local store-to-load forwarding for multi-store memories:
        # if all stores & loads of m_idx are within single blocks without cross-block reads,
        # forward local stores to subsequent loads in the same block.
        stores_by_block: dict[str, list[tuple[int, int]]] = {}
        for sb, si, sval in stores:
            stores_by_block.setdefault(sb, []).append((si, sval))
        loads_by_block: dict[str, list[int]] = {}
        for lb, li, _ in loads:
            loads_by_block.setdefault(lb, []).append(li)

        can_local_forward = True
        local_map: dict[tuple[str, int], int] = {}
        for lb, l_indices in loads_by_block.items():
            s_list = sorted(stores_by_block.get(lb, []))
            for li in l_indices:
                prior = [sval for si, sval in s_list if si < li]
                if not prior:
                    can_local_forward = False
                    continue
                local_map[(lb, li)] = prior[-1]

        if can_local_forward:
            promoted_loads.update(local_map)
            for sb, si, _ in stores:
                dead_stores.add((sb, si))
            fully_promoted_mems.add(m_idx)
        elif allow_partial_block_forward and local_map:
            # Even when some blocks read cross-block, same-block store->load forwarding
            # on a non-escaping scalar is strictly sound and unlocks constant branch folding.
            promoted_loads.update(local_map)

    if not promoted_loads and not fully_promoted_mems:
        return function

    # Re-index remaining memory objects if any were fully promoted
    remaining_memories = [
        m for m in function.memory_objects if m.index not in fully_promoted_mems
    ]
    mem_remap = {m.index: new_i for new_i, m in enumerate(remaining_memories)}
    new_memory_objects = tuple(
        replace(m, index=mem_remap[m.index]) for m in remaining_memories
    )

    new_blocks: list[IRBasicBlock] = []
    for block in function.blocks:
        new_insns: list[IRInstruction] = []
        for idx, ins in enumerate(block.instructions):
            if (block.name, idx) in dead_stores:
                continue
            if (block.name, idx) in promoted_loads:
                src_reg = promoted_loads[(block.name, idx)]
                new_insns.append(
                    IRInstruction(
                        opcode=IROpcode.MOVE,
                        result=ins.result,
                        operands=(src_reg,),
                        location=ins.location,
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
        memory_objects=new_memory_objects,
    )
