from __future__ import annotations

from dataclasses import dataclass

from ...assembly import AssemblyFunction, AssemblyOpcode, AssemblyType
from .allocation import analyze_allocation
from .instruction_budget import natural_loop_block_labels

_SCALAR_TYPES = frozenset(
    {
        AssemblyType.TRIT,
        AssemblyType.TRYTE,
        AssemblyType.I64,
        AssemblyType.F64,
    }
)


@dataclass(frozen=True)
class SelectiveOptimizationDecision:
    apply_hp02: bool
    apply_hp03: bool
    apply_hp10: bool
    reason: str
    metrics: dict[str, int]


def evaluate_function_cost_model(function: AssemblyFunction) -> SelectiveOptimizationDecision:
    """Select HP-02/HP-03/HP-10 per function from CFG, register pressure, and loop features."""
    if function.external or len(function.blocks) <= 1:
        return SelectiveOptimizationDecision(
            apply_hp02=False,
            apply_hp03=False,
            apply_hp10=False,
            reason="trivial_or_external",
            metrics={"blocks": len(function.blocks)},
        )

    reg_count = len(function.all_register_types)
    spill_count = len(analyze_allocation(function).stack_resident_registers)
    block_count = len(function.blocks)
    loop_blocks = natural_loop_block_labels(function)
    scalar_mems = sum(
        1
        for m in function.memory_objects
        if m.length == 1 and m.element_type in _SCALAR_TYPES
    )
    loop_slice_loads = 0
    loop_slice_stores = 0
    for block in function.blocks:
        if block.label not in loop_blocks:
            continue
        for ins in block.instructions:
            if ins.opcode is AssemblyOpcode.TSLOAD and not ins.bounds_proven:
                loop_slice_loads += 1
            elif ins.opcode is AssemblyOpcode.TSSTORE and not ins.bounds_proven:
                loop_slice_stores += 1

    loop_slice_checks = loop_slice_loads + loop_slice_stores

    # V4.5 spill-pressure gate: loop versioning (HP-03) and HP-10 hurt under heavy spill pressure,
    # whereas scalar promotion (HP-02) reduces loop stack-memory traffic even when spills > 16.
    low_spill_pressure = spill_count <= 16
    apply_hp02 = scalar_mems > 0 and reg_count <= 512
    apply_hp03 = len(loop_blocks) > 0 and loop_slice_checks >= 1 and block_count <= 48 and low_spill_pressure
    apply_hp10 = (not (apply_hp02 and apply_hp03)) and loop_slice_loads >= 1 and low_spill_pressure

    metrics = {
        "blocks": block_count,
        "regs": reg_count,
        "spills": spill_count,
        "loop_blocks": len(loop_blocks),
        "scalar_mems": scalar_mems,
        "loop_slice_loads": loop_slice_loads,
        "loop_slice_stores": loop_slice_stores,
    }
    return SelectiveOptimizationDecision(
        apply_hp02=apply_hp02,
        apply_hp03=apply_hp03,
        apply_hp10=apply_hp10,
        reason="cfg_cost_model",
        metrics=metrics,
    )
