"""V17: guarded dynamic-width interval proofs for native S3 slice loads.

Requires an existing source/IR guard `width >= 3` whose true edge
dominates the candidate block. The source's false branch is untouched
and acts as its original fallback. This pass does not manufacture a
preheader or hoist/reorder any instruction.

Inside one straight-line block, two earlier *checked* TSLOADs at the
low and high offsets bound later TSLOAD indices of the affine form
`base + coefficient*width + constant`. Coefficients/constant terms
and non-width base terms must match exactly, with strict ordering for
all widths >=3. Signed i64 arithmetic stays checked and in original
order, so invalid index, overflow and initialization traps remain.

Experimental, false by default. Not a general loop-range analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ...assembly import AssemblyFunction, AssemblyOpcode, AssemblyType
from .liveness import instruction_use_def

# A narrow positive allowlist: any unknown opcode invalidates evidence.
_PURE = frozenset({
    "TCONST", "TMOV", "TADD", "TLOAD", "TSLOAD", "TRET",
    "TJMP", "TBR3", "TINV", "TMUL", "TDIV", "TREL",
    "TCMP", "TMIN", "TMAX", "TSLEN",
})
_COEFF_LIMIT = 4
_CONST_LIMIT = 64
_MAX_TERMS = 6

# AffineForm = (sorted ((virtual_register, generation, coefficient),...), const)

@dataclass(frozen=True, slots=True)
class DynamicIntervalWitnessV17:
    block: str
    lower_site: int
    upper_site: int
    eliminated_site: int
    lower_dynamic: tuple[int, int]
    upper_dynamic: tuple[int, int]
    target_dynamic: tuple[int, int]
    guarded_width_register: int
    guarded_true_edge: tuple[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "block": self.block,
            "lower_site": self.lower_site,
            "upper_site": self.upper_site,
            "eliminated_site": self.eliminated_site,
            "lower_dynamic": list(self.lower_dynamic),
            "upper_dynamic": list(self.upper_dynamic),
            "target_dynamic": list(self.target_dynamic),
            "guarded_width_register": self.guarded_width_register,
            "guarded_true_edge": list(self.guarded_true_edge),
        }


@dataclass(frozen=True, slots=True)
class DynamicIntervalV17Stats:
    proven_interior_loads: int = 0
    candidate_checked_loads: int = 0
    rejected_blocks_without_dominating_guard: int = 0
    memory_barriers: int = 0
    hp03_skip: bool = False
    witnesses: tuple[DynamicIntervalWitnessV17, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "proven_interior_loads": self.proven_interior_loads,
            "candidate_checked_loads": self.candidate_checked_loads,
            "rejected_blocks_without_dominating_guard":
                self.rejected_blocks_without_dominating_guard,
            "memory_barriers": self.memory_barriers,
            "hp03_skip": self.hp03_skip,
            "witnesses": [w.to_dict() for w in self.witnesses],
        }


def _successors(block, labels: set[str]) -> tuple[str, ...]:
    if not block.instructions:
        return ()
    term = block.instructions[-1]
    if term.opcode is AssemblyOpcode.TJMP:
        return tuple(x for x in term.labels[:1] if x in labels)
    if term.opcode is AssemblyOpcode.TBR3:
        return tuple(dict.fromkeys(x for x in term.labels if x in labels))
    return ()


def _reachable(function: AssemblyFunction, omitted_edge=None) -> set[str]:
    if not function.blocks:
        return set()
    labels = {b.label for b in function.blocks}
    by_label = {b.label:b for b in function.blocks}
    reached = set()
    queue = [function.blocks[0].label]
    while queue:
        lbl = queue.pop()
        if lbl in reached:
            continue
        reached.add(lbl)
        for target in _successors(by_label[lbl], labels):
            if (lbl,target)==omitted_edge:
                continue
            if target not in reached:
                queue.append(target)
    return reached


def _eligible_guard_edges(function: AssemblyFunction):
    """Return (immutable width parameter, true edge, true-edge dominated blocks).

    A TREL(>=) yielding -1 branches to TBR3 label[0] on true. The
    guard's width must be a single-definition i64 function parameter.
    The branch must have a genuine, distinct false successor. Edge
    dominance is checked by removing the true edge and recomputing
    reachability from entry. A path through false cannot certify true.
    """
    param_types = {
        p.register:p.type for p in function.parameters
        if p.type is AssemblyType.I64
    }
    if not param_types:
        return ()
    written = set()
    for block in function.blocks:
        for ins in block.instructions:
            try:
                _,defs = instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                return ()
            written.update(defs)
    eligible = set(param_types)-written
    if not eligible:
        return ()
    reachable = _reachable(function)
    results = []
    for block in function.blocks:
        if block.label not in reachable or len(block.instructions)<3:
            continue
        branch=block.instructions[-1]
        if branch.opcode is not AssemblyOpcode.TBR3 or len(branch.labels)!=3:
            continue
        true_lbl,neutral_lbl,positive_lbl=branch.labels
        if true_lbl in {neutral_lbl,positive_lbl}:
            continue
        reg_to_const = {}
        rel_to_width = {}
        # This guard is accepted only if TCONST and TREL feed the
        # terminator without intermediate redefinitions.
        for ins in block.instructions[:-1]:
            try:
                _,defs=instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                rel_to_width.clear()
                reg_to_const.clear()
                break
            for reg in defs:
                reg_to_const.pop(reg,None)
                rel_to_width.pop(reg,None)
            if (
                ins.opcode is AssemblyOpcode.TCONST
                and len(ins.registers)==1
                and type(ins.immediate) is int
            ):
                reg_to_const[ins.registers[0]]=ins.immediate
            elif (
                ins.opcode is AssemblyOpcode.TREL
                and len(ins.registers)==3
                and ins.immediate==5  # signed >=, -1 on true
                and ins.registers[1] in eligible
                and reg_to_const.get(ins.registers[2])==3
            ):
                rel_to_width[ins.registers[0]]=ins.registers[1]
        width=rel_to_width.get(branch.registers[0]) if branch.registers else None
        if width is None:
            continue
        edge=(block.label,true_lbl)
        reachable_without=_reachable(function,edge)
        dominated=frozenset(reachable-reachable_without)
        if dominated:
            results.append((width,edge,dominated))
    return tuple(results)


def _form_normalize(terms: dict[tuple[int,int],int],const:int):
    reduced=tuple(sorted(
        (reg,generation,coefficient)
        for (reg,generation),coefficient in terms.items() if coefficient
    ))
    if (
        len(reduced)>_MAX_TERMS
        or abs(const)>_CONST_LIMIT
        or any(abs(item[2])>_COEFF_LIMIT for item in reduced)
    ):
        return None
    return reduced,const


def _add_form(a,b):
    if a is None or b is None:
        return None
    x={ (reg,generation): coeff for reg,generation,coeff in a[0] }
    for reg,generation,coeff in b[0]:
        x[(reg,generation)]=x.get((reg,generation),0)+coeff
    return _form_normalize(x,a[1]+b[1])


def _split_form(form, width:int):
    if form is None:
        return None
    coeff=0
    others=[]
    for reg,generation,c in form[0]:
        if (reg,generation)==(width,0):
            coeff=c
        else:
            others.append((reg,generation,c))
    if not (0<=coeff<=2 and -_CONST_LIMIT<=form[1]<=_CONST_LIMIT):
        return None
    return tuple(others),(coeff,form[1])


def _strictly_between(lo,mid,hi):
    # For all w>=3, (a*w+b) grows monotonically iff a>=0
    # and the difference at w=3 is positive.
    def less(a,b):
        da=b[0]-a[0]
        db=b[1]-a[1]
        return da>=0 and 3*da+db>0
    return less(lo,mid) and less(mid,hi)


def prove_dynamic_intervals_v17(
    function: AssemblyFunction,
) -> tuple[AssemblyFunction, DynamicIntervalV17Stats]:
    if function.external or not function.blocks:
        return function,DynamicIntervalV17Stats()

    if any(
        "__fast_" in b.label and any(i.bounds_proven for i in b.instructions)
        for b in function.blocks
    ):
        return function,DynamicIntervalV17Stats(hp03_skip=True)

    guarded_edges=_eligible_guard_edges(function)
    if not guarded_edges:
        return function,DynamicIntervalV17Stats(
            rejected_blocks_without_dominating_guard=sum(
                any(i.opcode is AssemblyOpcode.TSLOAD for i in b.instructions)
                for b in function.blocks
            )
        )
    types=function.all_register_types
    new_blocks=[]
    checked=proven=barriers=rejected=0
    records=[]
    for block in function.blocks:
        candidates=[
            (width,edge) for width,edge,dominated in guarded_edges
            if block.label in dominated
        ]
        if len(candidates)!=1:
            if any(i.opcode is AssemblyOpcode.TSLOAD for i in block.instructions):
                rejected+=1
            new_blocks.append(block)
            continue
        width,edge=candidates[0]
        generations:dict[int,int]={}
        forms:dict[int,object]={}
        bounds:dict[tuple[object,...],list[tuple[tuple[int,int],int]]]={}
        result=[]
        for index,ins in enumerate(block.instructions):
            op=ins.opcode.name
            regs=ins.registers
            def current(reg):
                return forms.get(reg,(((reg,generations.get(reg,0),1),),0))
            try:
                _,defs=instruction_use_def(ins)
            except (ValueError,KeyError,TypeError,IndexError):
                bounds.clear()
                forms.clear()
                barriers+=1
                defs=frozenset(regs)
            if op not in _PURE:
                # Do not allow a future side-effecting opcode to
                # retain checked endpoint evidence.
                bounds.clear()
                forms.clear()
                barriers+=1
            pending=None
            if op=="TCONST" and len(regs)==1 and type(ins.immediate) is int:
                if types.get(regs[0]) is AssemblyType.I64:
                    pending=_form_normalize({},ins.immediate)
            elif op=="TMOV" and len(regs)==2:
                pending=current(regs[1])
            elif op=="TADD" and len(regs)==3:
                if all(types.get(r) is AssemblyType.I64 for r in regs):
                    pending=_add_form(current(regs[1]),current(regs[2]))
            if op=="TSLOAD" and len(regs)==4 and not ins.bounds_proven:
                _,ref,length,index_reg=regs
                if types.get(index_reg) is AssemblyType.I64:
                    split=_split_form(current(index_reg),width)
                    if split is not None:
                        anchors,dynamic=split
                        # The guard's width must be an actual independent
                        # dynamic contribution, not a constant-only V16
                        # case (which has its own optimizer).
                        if anchors and dynamic[0] in (0,1,2):
                            site_key=(
                                ref,generations.get(ref,0),
                                length,generations.get(length,0),
                                ins.reference_target,anchors,
                            )
                            seen=bounds.setdefault(site_key,[])
                            pair=next((
                                (lower,lower_site,upper,upper_site)
                                for lower,lower_site in seen
                                for upper,upper_site in seen
                                if lower_site<index and upper_site<index
                                and _strictly_between(lower,dynamic,upper)
                            ),None)
                            if pair:
                                lo,lo_site,hi,hi_site=pair
                                ins=replace(ins,bounds_proven=True)
                                proven+=1
                                records.append(DynamicIntervalWitnessV17(
                                    block.label,lo_site,hi_site,index,
                                    lo,hi,dynamic,width,edge,
                                ))
                            else:
                                seen.append((dynamic,index))
                                checked+=1
            result.append(ins)
            for reg in defs:
                generations[reg]=generations.get(reg,0)+1
                forms.pop(reg,None)
            if len(defs)==1 and pending is not None:
                forms[next(iter(defs))]=pending
        new_blocks.append(replace(block,instructions=tuple(result)))
    return (
        replace(function,blocks=tuple(new_blocks)) if proven else function,
        DynamicIntervalV17Stats(
            proven,checked,rejected,barriers,False,tuple(records),
        ),
    )
