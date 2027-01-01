"""V15 opt-in conservative local reuse of duplicate slice bounds proofs.

A checked TSLOAD witnesses bounds for a subsequent identical index,
length, pointer, and element type in the same straight-line block.
No cross-branch or cross-memory-side-effect inference. A prior TSLOAD
marked by HP03 cannot witness the eliminated check. The second load
is retained and native instruction-budget accounting is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
from ...assembly import AssemblyFunction
from .liveness import instruction_use_def


@dataclass(frozen=True,slots=True)
class SliceBoundsReuseV15Stats:
    reused_checks:int
    original_checked_loads:int
    conservative_barriers:int
    skipped_due_to_existing_hp03_fast_path:bool=False

    def to_dict(self)->dict[str,int|bool]:
        return {
            "reused_checks":self.reused_checks,
            "original_checked_loads":self.original_checked_loads,
            "conservative_barriers":self.conservative_barriers,
            "skipped_due_to_existing_hp03_fast_path":self.skipped_due_to_existing_hp03_fast_path,
        }


_BARRIERS=frozenset({
    "TCALL","TSTORE","TSSTORE","TREFSTORE","TADDR","TREFLOAD",
    "TSLICE_NO_ALIAS","TVEC_STORE_F64X2","TVEC_STORE_F64X4",
    "TAGGADDR","TAGGLOAD","TAGGFIELDADDR",
})


def reuse_proven_slice_load_bounds_v15(
    function:AssemblyFunction,
)->tuple[AssemblyFunction,SliceBoundsReuseV15Stats]:
    if function.external or not function.blocks:
        return function,SliceBoundsReuseV15Stats(0,0,0)
    # HP03 has already created a fast copy with proven bounds. Altering
    # its slow copy changes register pressure/branch layout without
    # improving the hot path. V14/V15 A/B showed measurable regressions.
    # Fail closed on the entire function instead of weakening HP03.
    if any(
        "__fast_" in block.label
        and any(ins.bounds_proven for ins in block.instructions)
        for block in function.blocks
    ):
        return function,SliceBoundsReuseV15Stats(0,0,0,True)
    scalar_memory={m.index for m in function.memory_objects if m.length==1}
    escaped={
        ins.memory for b in function.blocks for ins in b.instructions
        if ins.opcode.name in {"TADDR","TAGGADDR"} and ins.memory is not None
    }
    scalar_memory.difference_update(escaped)
    updated=[]
    reused=checked=barriers=0
    for block in function.blocks:
        versions:dict[int,int]={}
        aliases:dict[int,tuple[object,...]]={}
        witnessed:set[tuple[object,...]]=set()
        instructions=[]
        for ins in block.instructions:
            op=ins.opcode.name
            regs=ins.registers
            def token(reg:int)->tuple[object,...]:
                return aliases.get(reg,("reg",reg,versions.get(reg,0)))
            try:
                _,defs=instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                witnessed.clear()
                aliases.clear()
                defs=frozenset(regs)
                barriers+=1
            if op in _BARRIERS or op.startswith(("TAGG","TVEC_STORE")):
                witnessed.clear()
                aliases.clear()
                barriers+=1
            pending=None
            if op=="TMOV" and len(regs)==2:
                pending=token(regs[1])
            elif op=="TLOAD" and len(regs)==2 and ins.memory in scalar_memory:
                # The actual TLOAD bounds check is kept. If successful,
                # a length-one scalar cell can yield only one value.
                pending=("scalar_cell",ins.memory)
            if op=="TSLOAD" and len(regs)==4:
                _,reference,length,index=regs
                key=(token(reference),token(length),token(index),
                     ins.reference_target)
                if not ins.bounds_proven:
                    if key in witnessed:
                        ins=replace(ins,bounds_proven=True)
                        reused+=1
                    else:
                        witnessed.add(key)
                        checked+=1
            instructions.append(ins)
            for reg in defs:
                versions[reg]=versions.get(reg,0)+1
                aliases.pop(reg,None)
            if pending is not None and len(defs)==1:
                aliases[next(iter(defs))]=pending
        updated.append(replace(block,instructions=tuple(instructions)))
    return (
        replace(function,blocks=tuple(updated)) if reused else function,
        SliceBoundsReuseV15Stats(reused,checked,barriers),
    )
