"""CFG-aware register liveness analysis for S3 Assembly."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from ...assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
)


@dataclass(frozen=True, slots=True)
class InstructionLiveness:
    instruction: AssemblyInstruction
    uses: frozenset[int]
    defs: frozenset[int]
    live_before: frozenset[int]
    live_after: frozenset[int]


@dataclass(frozen=True, slots=True)
class BlockLiveness:
    use: frozenset[int]
    defs: frozenset[int]
    live_in: frozenset[int]
    live_out: frozenset[int]
    instructions: tuple[InstructionLiveness, ...]


@dataclass(frozen=True, slots=True)
class FunctionLiveness:
    blocks: dict[str, BlockLiveness]

    def for_instruction(self, instruction: AssemblyInstruction) -> InstructionLiveness:
        for block_liveness in self.blocks.values():
            for inst_liveness in block_liveness.instructions:
                if inst_liveness.instruction is instruction:
                    return inst_liveness
        raise ValueError("Instruction not found in function liveness")

    def live_across_call(self, instruction: AssemblyInstruction) -> frozenset[int]:
        if instruction.opcode is not AssemblyOpcode.TCALL:
            raise ValueError("Instruction is not a call")
        inst_liveness = self.for_instruction(instruction)
        return (inst_liveness.live_before & inst_liveness.live_after) - inst_liveness.defs


_EMPTY_FS: frozenset[int] = frozenset()
_SINGLETON_FS: tuple[frozenset[int], ...] = tuple(frozenset((r,)) for r in range(512))


def _fs1(register: int) -> frozenset[int]:
    if 0 <= register < 512:
        return _SINGLETON_FS[register]
    return frozenset((register,))


@lru_cache(maxsize=4096)
def _mask_to_frozenset(mask: int) -> frozenset[int]:
    if not mask:
        return _EMPTY_FS
    if not (mask & (mask - 1)):
        return _fs1(mask.bit_length() - 1)
    regs: list[int] = []
    append = regs.append
    while mask:
        lsb = mask & -mask
        append(lsb.bit_length() - 1)
        mask ^= lsb
    return frozenset(regs)


_ONE_TO_ZERO_MASK_OPS = frozenset({"TCONST", "TCONST_STR"})
_TWO_TO_ONE_MASK_OPS = frozenset({"TMOV", "TINV", "TCVT", "TLOAD", "TAGGLOAD", "TAGGFIELDADDR", "TREFLOAD"})
_THREE_TO_ZERO_DEST_ONE_OPS = frozenset({"TADD", "TNDIFF", "TMUL", "TDIV", "TREL", "TMIN", "TMAX", "TCMP"})
_TAIL_USES_DEST0_OPS = frozenset({
    "TADDR", "TAGGADDR", "TSLEN",
    "TSLICE_NO_ALIAS", "TVEC_CPU_HAS_SSE2", "TVEC_CPU_HAS_AVX2", "TVEC_CPU_HAS_FMA",
    "TVEC_LOAD_F64X2", "TVEC_SPLAT_F64X2", "TVEC_ADD_F64X2", "TVEC_SUB_F64X2",
    "TVEC_MUL_F64X2", "TVEC_DIV_F64X2", "TVEC_REDUCE_ADD_F64X2", "TVEC_ORDERED_ADD_F64X2",
    "TVEC_LOAD_F64X4", "TVEC_SPLAT_F64X4", "TVEC_ADD_F64X4", "TVEC_SUB_F64X4",
    "TVEC_MUL_F64X4", "TVEC_DIV_F64X4", "TVEC_FMA_F64X4", "TVEC_REDUCE_ADD_F64X4",
    "TVEC_ORDERED_ADD_F64X4",
})
_ALL_USES_ZERO_DEF_OPS = frozenset({"TRET", "TREFSTORE", "TVEC_STORE_F64X2", "TVEC_STORE_F64X4"})


def _instruction_use_def_masks(
    instruction: AssemblyInstruction,
    *,
    ignore_proven_slice_lengths: bool = False,
) -> tuple[int, int]:
    """Fast integer bitmask equivalent of ``instruction_use_def``."""
    op_name = instruction.opcode.name
    regs = instruction.registers

    if op_name in _ONE_TO_ZERO_MASK_OPS:
        return 0, 1 << regs[0]
    if op_name in _TWO_TO_ONE_MASK_OPS:
        return 1 << regs[1], 1 << regs[0]
    if op_name in _THREE_TO_ZERO_DEST_ONE_OPS:
        return (1 << regs[1]) | (1 << regs[2]), 1 << regs[0]
    if op_name == "TSTORE":
        return (1 << regs[0]) | (1 << regs[1]), 0
    if op_name == "TJMP" or op_name == "TVEC_ZEROUPPER":
        return 0, 0
    if op_name == "TBR3":
        return 1 << regs[0], 0
    if op_name == "TSLOAD":
        if ignore_proven_slice_lengths and instruction.bounds_proven:
            return (1 << regs[1]) | (1 << regs[3]), 1 << regs[0]
        um = 0
        for r in regs[1:]:
            um |= 1 << r
        return um, 1 << regs[0]
    if op_name == "TSSTORE":
        if ignore_proven_slice_lengths and instruction.bounds_proven:
            return (1 << regs[0]) | (1 << regs[2]) | (1 << regs[3]), 0
        um = 0
        for r in regs:
            um |= 1 << r
        return um, 0
    if op_name in _TAIL_USES_DEST0_OPS:
        um = 0
        for r in regs[1:]:
            um |= 1 << r
        return um, 1 << regs[0]
    if op_name in _ALL_USES_ZERO_DEF_OPS:
        um = 0
        for r in regs:
            um |= 1 << r
        return um, 0
    if op_name == "TCALL":
        um = 0
        for r in instruction.argument_registers:
            um |= 1 << r
        dm = 0
        for r in instruction.result_registers:
            dm |= 1 << r
        return um, dm
    raise ValueError(f"Unhandled AssemblyOpcode: {instruction.opcode}")


def _solve_liveness_masks(
    function: AssemblyFunction,
    *,
    ignore_proven_slice_lengths: bool = False,
) -> tuple[list[int], list[int], list[int], list[int], list[list[tuple[int, int]]]]:
    blocks = function.blocks
    n = len(blocks)
    label_to_idx = {block.label: idx for idx, block in enumerate(blocks)}
    succs_idx: list[tuple[int, ...]] = []
    t_jmp = AssemblyOpcode.TJMP
    t_br3 = AssemblyOpcode.TBR3

    for block in blocks:
        if not block.instructions:
            succs_idx.append(())
            continue
        term = block.instructions[-1]
        op = term.opcode
        if op is t_jmp:
            t_lbl = term.labels[0]
            succs_idx.append((label_to_idx[t_lbl],) if t_lbl in label_to_idx else ())
        elif op is t_br3:
            seen: list[int] = []
            for t_lbl in term.labels:
                if t_lbl in label_to_idx:
                    ti = label_to_idx[t_lbl]
                    if ti not in seen:
                        seen.append(ti)
            succs_idx.append(tuple(seen))
        else:
            succs_idx.append(())

    use_masks = [0] * n
    def_masks = [0] * n
    block_inst_ud_masks: list[list[tuple[int, int]]] = []

    for bi, block in enumerate(blocks):
        use_m = 0
        def_m = 0
        inst_ud: list[tuple[int, int]] = []
        append_ud = inst_ud.append
        for inst in block.instructions:
            u_m, d_m = _instruction_use_def_masks(
                inst,
                ignore_proven_slice_lengths=ignore_proven_slice_lengths,
            )
            append_ud((u_m, d_m))
            use_m |= u_m & ~def_m
            def_m |= d_m
        use_masks[bi] = use_m
        def_masks[bi] = def_m
        block_inst_ud_masks.append(inst_ud)

    visited = [False] * n
    postorder: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack: list[tuple[int, int]] = [(start, 0)]
        while stack:
            bi, s_i = stack[-1]
            succs = succs_idx[bi]
            if s_i < len(succs):
                stack[-1] = (bi, s_i + 1)
                nxt = succs[s_i]
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, 0))
            else:
                stack.pop()
                postorder.append(bi)

    live_in_m = [0] * n
    live_out_m = [0] * n
    changed = True
    while changed:
        changed = False
        for bi in postorder:
            new_out = 0
            for si in succs_idx[bi]:
                new_out |= live_in_m[si]
            new_in = use_masks[bi] | (new_out & ~def_masks[bi])
            if new_in != live_in_m[bi] or new_out != live_out_m[bi]:
                live_in_m[bi] = new_in
                live_out_m[bi] = new_out
                changed = True

    return use_masks, def_masks, live_in_m, live_out_m, block_inst_ud_masks


def analyze_interference_masks(
    function: AssemblyFunction,
    all_vregs: set[int],
    *,
    ignore_proven_slice_lengths: bool = False,
    bitwise_callees: object = (),
) -> tuple[dict[int, int], dict[int, frozenset[int]]]:
    """Compute virtual-register interference bitmasks without building FunctionLiveness."""
    adj_mask: dict[int, int] = {r: 0 for r in all_vregs}
    call_survivors: dict[int, frozenset[int]] = {}
    if not function.blocks:
        return adj_mask, call_survivors

    _, _, _, live_out_m, block_inst_ud_masks = _solve_liveness_masks(
        function,
        ignore_proven_slice_lengths=ignore_proven_slice_lengths,
    )
    seen_cliques: set[int] = set()
    tcall_op = AssemblyOpcode.TCALL

    for bi, block in enumerate(function.blocks):
        la_m = live_out_m[bi]
        for inst, (u_m, d_m) in zip(reversed(block.instructions), reversed(block_inst_ud_masks[bi])):
            lb_m = u_m | (la_m & ~d_m)
            if lb_m & (lb_m - 1) and lb_m not in seen_cliques:
                seen_cliques.add(lb_m)
                m = lb_m
                while m:
                    lsb = m & -m
                    adj_mask[lsb.bit_length() - 1] |= lb_m
                    m ^= lsb
            if la_m & (la_m - 1) and la_m not in seen_cliques:
                seen_cliques.add(la_m)
                m = la_m
                while m:
                    lsb = m & -m
                    adj_mask[lsb.bit_length() - 1] |= la_m
                    m ^= lsb
            if d_m and la_m:
                md = d_m
                while md:
                    lsb = md & -md
                    adj_mask[lsb.bit_length() - 1] |= la_m
                    md ^= lsb
                mr = la_m
                while mr:
                    lsb = mr & -mr
                    adj_mask[lsb.bit_length() - 1] |= d_m
                    mr ^= lsb
            if inst.opcode is tcall_op and inst.callee not in bitwise_callees:
                call_survivors[id(inst)] = _mask_to_frozenset((lb_m & la_m) & ~d_m)
            la_m = lb_m

    return adj_mask, call_survivors


def instruction_use_def(
    instruction: AssemblyInstruction,
    *,
    ignore_proven_slice_lengths: bool = False,
) -> tuple[frozenset[int], frozenset[int]]:
    """Determine registers used and defined by a single S3 Assembly instruction.

    Fail-closed: if an unknown opcode is encountered, raises a ValueError.
    """
    opcode = instruction.opcode
    op_name = opcode.name
    regs = instruction.registers

    if op_name in _ONE_TO_ZERO_MASK_OPS:
        return _EMPTY_FS, _fs1(regs[0])
    if op_name in _TWO_TO_ONE_MASK_OPS:
        return _fs1(regs[1]), _fs1(regs[0])
    if op_name in _THREE_TO_ZERO_DEST_ONE_OPS:
        return frozenset((regs[1], regs[2])), _fs1(regs[0])
    if op_name == "TSTORE":
        return frozenset((regs[0], regs[1])), _EMPTY_FS
    if op_name == "TJMP" or op_name == "TVEC_ZEROUPPER":
        return _EMPTY_FS, _EMPTY_FS
    if op_name == "TBR3":
        return _fs1(regs[0]), _EMPTY_FS
    if op_name == "TRET":
        return frozenset(regs) if regs else _EMPTY_FS, _EMPTY_FS
    if op_name == "TCALL":
        return frozenset(instruction.argument_registers), frozenset(instruction.result_registers)
    if op_name == "TSLOAD":
        if ignore_proven_slice_lengths and instruction.bounds_proven:
            return frozenset((regs[1], regs[3])), _fs1(regs[0])
        return frozenset(regs[1:]), _fs1(regs[0])
    if op_name == "TSSTORE":
        if ignore_proven_slice_lengths and instruction.bounds_proven:
            return frozenset((regs[0], regs[2], regs[3])), _EMPTY_FS
        return frozenset(regs), _EMPTY_FS
    if op_name in _TAIL_USES_DEST0_OPS:
        return frozenset(regs[1:]), _fs1(regs[0])
    if op_name == "TREFSTORE" or op_name == "TVEC_STORE_F64X2" or op_name == "TVEC_STORE_F64X4":
        return frozenset(regs), _EMPTY_FS
    raise ValueError(f"Unhandled AssemblyOpcode: {opcode}")


def analyze_liveness(
    function: AssemblyFunction,
    *,
    ignore_proven_slice_lengths: bool = False,
) -> FunctionLiveness:
    """Perform CFG-aware backwards liveness analysis on an AssemblyFunction."""
    blocks = function.blocks
    n = len(blocks)
    if n == 0:
        return FunctionLiveness(blocks={})

    # 1. Map block labels to dense integer indices and resolve successor indices
    label_to_idx = {block.label: idx for idx, block in enumerate(blocks)}
    succs_idx: list[tuple[int, ...]] = []
    t_jmp = AssemblyOpcode.TJMP
    t_br3 = AssemblyOpcode.TBR3

    for block in blocks:
        if not block.instructions:
            succs_idx.append(())
            continue
        term = block.instructions[-1]
        op = term.opcode
        if op is t_jmp:
            t_lbl = term.labels[0]
            succs_idx.append((label_to_idx[t_lbl],) if t_lbl in label_to_idx else ())
        elif op is t_br3:
            seen: list[int] = []
            for t_lbl in term.labels:
                if t_lbl in label_to_idx:
                    ti = label_to_idx[t_lbl]
                    if ti not in seen:
                        seen.append(ti)
            succs_idx.append(tuple(seen))
        else:
            succs_idx.append(())

    # 2. Compute per-instruction use/def pairs once and build block bitmasks
    use_masks = [0] * n
    def_masks = [0] * n
    block_inst_ud: list[list[tuple[frozenset[int], frozenset[int]]]] = []

    for bi, block in enumerate(blocks):
        use_m = 0
        def_m = 0
        inst_ud: list[tuple[frozenset[int], frozenset[int]]] = []
        append_ud = inst_ud.append
        for inst in block.instructions:
            uses_i, defs_i = instruction_use_def(
                inst,
                ignore_proven_slice_lengths=ignore_proven_slice_lengths,
            )
            append_ud((uses_i, defs_i))
            for u in uses_i:
                bit = 1 << u
                if not (def_m & bit):
                    use_m |= bit
            for d in defs_i:
                def_m |= 1 << d
        use_masks[bi] = use_m
        def_masks[bi] = def_m
        block_inst_ud.append(inst_ud)

    # 3. Fixed-point backward liveness iteration in postorder using integer bitmasks
    visited = [False] * n
    postorder: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack: list[tuple[int, int]] = [(start, 0)]
        while stack:
            bi, s_i = stack[-1]
            succs = succs_idx[bi]
            if s_i < len(succs):
                stack[-1] = (bi, s_i + 1)
                nxt = succs[s_i]
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, 0))
            else:
                stack.pop()
                postorder.append(bi)

    live_in_m = [0] * n
    live_out_m = [0] * n
    changed = True
    while changed:
        changed = False
        for bi in postorder:
            new_out = 0
            for si in succs_idx[bi]:
                new_out |= live_in_m[si]
            new_in = use_masks[bi] | (new_out & ~def_masks[bi])
            if new_in != live_in_m[bi] or new_out != live_out_m[bi]:
                live_in_m[bi] = new_in
                live_out_m[bi] = new_out
                changed = True

    # 4. Backward scan within each block reusing precomputed (uses_i, defs_i)
    blocks_liveness: dict[str, BlockLiveness] = {}
    for bi, block in enumerate(blocks):
        live_in_fs = _mask_to_frozenset(live_in_m[bi])
        live_out_fs = _mask_to_frozenset(live_out_m[bi])
        use_fs = _mask_to_frozenset(use_masks[bi])
        def_fs = _mask_to_frozenset(def_masks[bi])
        current_live = live_out_fs
        inst_liveness_list: list[InstructionLiveness] = []
        append_inst = inst_liveness_list.append

        for inst, (uses_i, defs_i) in zip(reversed(block.instructions), reversed(block_inst_ud[bi])):
            live_after_i = current_live
            if not defs_i:
                live_before_i = current_live if not uses_i else (current_live | uses_i)
            elif not uses_i:
                live_before_i = current_live - defs_i
            else:
                live_before_i = uses_i | (current_live - defs_i)

            append_inst(
                InstructionLiveness(
                    instruction=inst,
                    uses=uses_i,
                    defs=defs_i,
                    live_before=live_before_i,
                    live_after=live_after_i,
                )
            )
            current_live = live_before_i

        inst_liveness_list.reverse()
        blocks_liveness[block.label] = BlockLiveness(
            use=use_fs,
            defs=def_fs,
            live_in=live_in_fs,
            live_out=live_out_fs,
            instructions=tuple(inst_liveness_list),
        )

    return FunctionLiveness(blocks=blocks_liveness)
