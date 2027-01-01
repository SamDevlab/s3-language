"""V18 optional function-entry guarded fast/slow loop versioning.

For programs with no source width>=3 guard, synthesize a non-trapping
signed-i64 comparison at the unique outer-loop preheader, clone only
the natural loop and its nested blocks with selective register
remapping, and preserve the original loop as its slow fallback.
A bounded single-basic-block leaf can use whole-block cloning.

V17's already-certified two-endpoint interval pass marks exactly six
interior bounds checks inside the compiler-created fast path.
All original arithmetic, load and failure instruction ordering is
preserved; guard dominance and checked endpoint identity must be
certified before any transformation is accepted.

Strict research opt-in, OFF by default. Bounds, overflow, failures
and all memory effects in the slow CFG remain unmodified.
"""
from __future__ import annotations

from dataclasses import dataclass,replace

from ...assembly import (
    AssemblyBlock,AssemblyFunction,AssemblyInstruction,
    AssemblyOpcode,AssemblyType,
)
from .dynamic_interval_v17 import prove_dynamic_intervals_v17
from .liveness import instruction_use_def

_MAX_SOURCE_BLOCKS = 24
_MAX_SOURCE_INSTRUCTIONS = 750
_MAX_CREATED_BLOCKS = 49  # new guard + 2*24
_MAX_SELECTED_WIDTHS = 6
_FAST_SUFFIX = "__v18_autoguard_fast"


@dataclass(frozen=True,slots=True)
class AutoGuardV18Stats:
    generated_guard:bool=False
    cloned_fast_blocks:int=0
    retained_slow_blocks:int=0
    eliminated_fast_bounds:int=0
    fallback_bounds_eliminated:int=0
    guarded_width_register:int|None=None
    witness_records:tuple[dict[str,object],...]=()
    refusal_reason:str=""

    def to_dict(self)->dict[str,object]:
        return {
            "generated_guard":self.generated_guard,
            "cloned_fast_blocks":self.cloned_fast_blocks,
            "retained_slow_blocks":self.retained_slow_blocks,
            "eliminated_fast_bounds":self.eliminated_fast_bounds,
            "fallback_bounds_eliminated":self.fallback_bounds_eliminated,
            "guarded_width_register":self.guarded_width_register,
            "witness_records":list(self.witness_records),
            "refusal_reason":self.refusal_reason,
        }


def _reject(reason:str):
    return AutoGuardV18Stats(refusal_reason=reason)


def _clone_function_guarded(
    function:AssemblyFunction,
    width:int,
)->AssemblyFunction:
    """Clone the full CFG and insert a cheap i64>=3 entry guard.

    All non-parameter virtual registers are remapped in the fast
    copy, including types/reference metadata; memory object indices
    are preserved because the two branches are mutually exclusive.
    """
    types=function.all_register_types
    params={p.register for p in function.parameters}
    cursor=max(types,default=-1)+1

    def alloc(t:AssemblyType):
        nonlocal cursor
        r=cursor
        cursor+=1
        return r,t

    guard_const,g_const_type=alloc(AssemblyType.I64)
    guard_condition,g_cond_type=alloc(AssemblyType.TRIT)
    remap={}
    added_types=[(guard_const,g_const_type),(guard_condition,g_cond_type)]
    for r in sorted(types):
        if r not in params:
            new,type_value=alloc(types[r])
            remap[r]=new
            added_types.append((new,type_value))
    labels={b.label:b.label+_FAST_SUFFIX for b in function.blocks}
    old_entry=function.blocks[0].label
    new_entry=labels[old_entry]
    new_guard_name="__v18_autoguard_entry"
    while new_guard_name in labels or new_guard_name in labels.values():
        new_guard_name += "_"

    guard=AssemblyBlock(new_guard_name,(
        AssemblyInstruction(AssemblyOpcode.TCONST,(guard_const,),immediate=3),
        AssemblyInstruction(
            AssemblyOpcode.TREL,
            (guard_condition,width,guard_const),
            immediate=5,  # signed width>=3
        ),
        AssemblyInstruction(
            AssemblyOpcode.TBR3,
            (guard_condition,),
            labels=(new_entry,old_entry,old_entry),
        ),
    ))

    clones=[]
    for b in function.blocks:
        instructions=tuple(
            replace(
                ins,
                registers=tuple(remap.get(r,r) for r in ins.registers),
                labels=tuple(labels.get(lbl,lbl) for lbl in ins.labels),
            )
            for ins in b.instructions
        )
        clones.append(AssemblyBlock(labels[b.label],instructions))

    return replace(
        function,
        blocks=(guard,*function.blocks,*clones),
        register_types=function.register_types+tuple(added_types),
        reference_targets=function.reference_targets+tuple(
            (remap[r],target,mutable)
            for r,target,mutable in function.reference_targets
            if r in remap
        ),
        reference_storage_sizes=function.reference_storage_sizes+tuple(
            (remap[r],size)
            for r,size in function.reference_storage_sizes
            if r in remap
        ),
        slice_registers=function.slice_registers+tuple(
            remap[r] for r in function.slice_registers if r in remap
        ),
    )


def _clone_outer_loop_guarded(
    function:AssemblyFunction,
    width:int,
)->AssemblyFunction|None:
    """Prefer one compiler-inserted preheader and two versions of the loop.

    A single normal preheader is mandatory. Loop-internal branches and
    returns are faithfully cloned; exits to blocks outside the loop
    continue to the shared original exit, preserving public behavior.
    """
    from .loop_bounds import _find_natural_loops,_successors

    known={b.label for b in function.blocks}
    loop_info=sorted(
        _find_natural_loops(function),
        key=lambda pair:len(pair[1]),reverse=True,
    )
    if not loop_info:
        return None
    header,loop_blocks=loop_info[0]
    # Do not version a non-stencil loop just because its CFG is largest.
    if not any(
        ins.opcode is AssemblyOpcode.TSLOAD
        for b in function.blocks if b.label in loop_blocks
        for ins in b.instructions
    ):
        return None
    external_entries=[
        (b.label,target)
        for b in function.blocks if b.label not in loop_blocks
        for target in _successors(b,known)
        if target in loop_blocks
    ]
    if len(external_entries)!=1:
        return None
    preheader_label,target=external_entries[0]
    if target!=header:
        return None
    preheader=next(b for b in function.blocks if b.label==preheader_label)
    if (
        not preheader.instructions
        or preheader.instructions[-1].opcode is not AssemblyOpcode.TJMP
        or preheader.instructions[-1].labels!=(header,)
    ):
        return None
    if 1+len(function.blocks)+len(loop_blocks)>_MAX_CREATED_BLOCKS:
        return None

    types=function.all_register_types
    params={p.register for p in function.parameters}
    cursor=max(types,default=-1)+1
    def alloc(t:AssemblyType):
        nonlocal cursor
        reg=cursor
        cursor+=1
        return reg,t

    guard_const,c_type=alloc(AssemblyType.I64)
    guard_result,r_type=alloc(AssemblyType.TRIT)
    added=[(guard_const,c_type),(guard_result,r_type)]
    # Registers generated inside the loop and live outside it keep
    # their original identity, so shared exits observe the same values.
    external_uses=set()
    loop_defined=set()
    for b in function.blocks:
        for ins in b.instructions:
            try:
                uses,defs=instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                return None
            if b.label in loop_blocks:
                loop_defined.update(defs)
            else:
                external_uses.update(uses)
    remap={}
    for r in sorted(loop_defined-external_uses-params):
        if r in types:
            new_reg,typ=alloc(types[r])
            remap[r]=new_reg
            added.append((new_reg,typ))
    labels={
        b.label:b.label+_FAST_SUFFIX
        for b in function.blocks if b.label in loop_blocks
    }
    name="__v18_autoguard_preheader"
    while name in known or name in labels.values():
        name+="_"
    guard=AssemblyBlock(name,(
        AssemblyInstruction(AssemblyOpcode.TCONST,(guard_const,),immediate=3),
        AssemblyInstruction(
            AssemblyOpcode.TREL,(guard_result,width,guard_const),
            immediate=5,
        ),
        AssemblyInstruction(
            AssemblyOpcode.TBR3,(guard_result,),
            labels=(labels[header],header,header),
        ),
    ))
    updated_preheader=replace(
        preheader,
        instructions=(
            *preheader.instructions[:-1],
            replace(preheader.instructions[-1],labels=(name,)),
        ),
    )
    fast_blocks=[]
    for b in function.blocks:
        if b.label not in loop_blocks:
            continue
        new_instructions=tuple(replace(
            ins,
            registers=tuple(remap.get(r,r) for r in ins.registers),
            labels=tuple(labels.get(lbl,lbl) for lbl in ins.labels),
        )for ins in b.instructions)
        fast_blocks.append(AssemblyBlock(labels[b.label],new_instructions))
    updated=[]
    for b in function.blocks:
        updated.append(updated_preheader if b.label==preheader_label else b)
        if b.label==preheader_label:
            updated.append(guard)
    updated.extend(fast_blocks)
    return replace(
        function,blocks=tuple(updated),
        register_types=function.register_types+tuple(added),
        reference_targets=function.reference_targets+tuple(
            (remap[r],target,mutable)
            for r,target,mutable in function.reference_targets
            if r in remap
        ),
        reference_storage_sizes=function.reference_storage_sizes+tuple(
            (remap[r],size)
            for r,size in function.reference_storage_sizes
            if r in remap
        ),
        slice_registers=function.slice_registers+tuple(
            remap[r] for r in function.slice_registers if r in remap
        ),
    )


def version_stencil_with_auto_guard_v18(
    function:AssemblyFunction,
)->tuple[AssemblyFunction,AutoGuardV18Stats]:
    if function.external:
        return function,_reject("EXTERNAL_FUNCTION")
    if not function.blocks or len(function.blocks)>_MAX_SOURCE_BLOCKS:
        return function,_reject("MISSING_OR_OVERSIZED_CFG")
    if sum(len(b.instructions) for b in function.blocks)>_MAX_SOURCE_INSTRUCTIONS:
        return function,_reject("EXCESSIVE_CODE_SIZE")
    if 1+2*len(function.blocks)>_MAX_CREATED_BLOCKS:
        return function,_reject("CLONE_BLOCK_BUDGET")
    if any(
        "__fast_" in b.label and any(i.bounds_proven for i in b.instructions)
        for b in function.blocks
    ):
        return function,_reject("HP03_ALREADY_VERSIONED")
    if any("__v18_" in b.label for b in function.blocks):
        return function,_reject("ALREADY_VERSIONED")

    # Existing V17 guard proof means the program does not need a
    # second source-width entry guard. Do not perturb its CFG.
    _,prior=prove_dynamic_intervals_v17(function)
    if prior.proven_interior_loads:
        return function,_reject("EXISTING_SOURCE_GUARD")

    # Fail closed on opaque calls/writes; this V18 study is a pure
    # read-only stencil, not general program cloning.
    if any(
        ins.opcode.name in {
            "TCALL","TSSTORE","TREFSTORE","TADDR","TAGGADDR",
            "TVEC_STORE_F64X2","TVEC_STORE_F64X4",
        }
        for block in function.blocks for ins in block.instructions
    ):
        return function,_reject("UNSUPPORTED_SIDE_EFFECT")

    widths=[
        param.register for param in function.parameters
        if param.type is AssemblyType.I64
    ]
    if not widths or len(widths)>_MAX_SELECTED_WIDTHS:
        return function,_reject("NO_BOUNDED_I64_PARAMETER")

    written=set()
    for block in function.blocks:
        for ins in block.instructions:
            try:
                _,defs=instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                return function,_reject("UNKNOWN_IR_USE_DEF")
            written.update(defs)
    widths=[w for w in widths if w not in written]
    if not widths:
        return function,_reject("WIDTH_PARAMETER_REDEFINED")

    candidates=[]
    for width in widths:
        # Prefer versioning only the outermost natural loop. It
        # shares original initialization and exit blocks, unlike
        # the larger whole-function proof-of-concept clone.
        tentative=_clone_outer_loop_guarded(function,width)
        if tentative is None:
            if len(function.blocks)!=1:
                continue  # no unsafe fallback to full-function cloning
            tentative=_clone_function_guarded(function,width)
        optimized,proof=prove_dynamic_intervals_v17(tentative)
        valid_witnesses=tuple(
            w for w in proof.witnesses
            if w.block.endswith(_FAST_SUFFIX)
            and w.guarded_width_register==width
            and w.guarded_true_edge[0].startswith("__v18_autoguard_")
        )
        original_by_label={b.label:b for b in function.blocks}
        after_by_label={b.label:b for b in optimized.blocks}
        # The original slow path must remain instruction-for-
        # instruction identical except for its one preheader jump.
        slow_changed=False
        for label,before in original_by_label.items():
            after=after_by_label.get(label)
            if after is None:
                slow_changed=True
                break
            original_instructions=before.instructions
            current=after.instructions
            if (
                original_instructions
                and original_instructions[-1].opcode is AssemblyOpcode.TJMP
                and current[-1].opcode is AssemblyOpcode.TJMP
                and current[-1].labels[0].startswith("__v18_autoguard_preheader")
            ):
                original_instructions=original_instructions[:-1]
                current=current[:-1]
            if len(original_instructions)!=len(current) or any(
                x!=y or x.bounds_proven!=y.bounds_proven
                for x,y in zip(original_instructions,current)
            ):
                slow_changed=True
                break
        if (
            proof.proven_interior_loads==6
            and len(valid_witnesses)==6
            and not slow_changed
        ):
            candidates.append((width,optimized,valid_witnesses,proof))
    if len(candidates)!=1:
        return function,_reject(
            "NO_UNIQUE_CERTIFIED_DYNAMIC_STENCIL" if not candidates
            else "AMBIGUOUS_WIDTH_PARAMETER"
        )
    width,output,witnesses,proof=candidates[0]
    return output,AutoGuardV18Stats(
        generated_guard=True,
        cloned_fast_blocks=sum(
            b.label.endswith(_FAST_SUFFIX) for b in output.blocks
        ),
        retained_slow_blocks=len(function.blocks),
        eliminated_fast_bounds=proof.proven_interior_loads,
        fallback_bounds_eliminated=0,
        guarded_width_register=width,
        witness_records=tuple(w.to_dict() for w in witnesses),
    )
