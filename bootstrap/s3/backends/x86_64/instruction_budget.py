"""Experimental logical-instruction budget planning for x86-64 emission."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from statistics import median

from ...assembly import AssemblyFunction, AssemblyInstruction, AssemblyOpcode
from ...ir import BITWISE_INTRINSIC_SIGNATURES


MIN_FAST_SEGMENT_WEIGHT = 2


class InstructionBudgetMode(str, Enum):
    PER_INSTRUCTION = "per-instruction"
    EXACT_SEGMENT = "exact-segment"
    LOOP_HYBRID = "loop-hybrid"


def parse_instruction_budget_mode(
    value: InstructionBudgetMode | str | None,
) -> InstructionBudgetMode:
    if value is None:
        return InstructionBudgetMode.PER_INSTRUCTION
    if isinstance(value, InstructionBudgetMode):
        return value
    try:
        return InstructionBudgetMode(value)
    except (TypeError, ValueError) as error:
        choices = ", ".join(mode.value for mode in InstructionBudgetMode)
        raise ValueError(
            f"instruction budget mode must be one of: {choices}"
        ) from error


@lru_cache(maxsize=1024)
def _cached_loop_analysis(
    cfg_signature: tuple[tuple[str, str | None, tuple[str, ...]], ...],
) -> tuple[tuple[tuple[str, int], ...], frozenset[str]]:
    if not cfg_signature:
        return (), frozenset()

    labels = [item[0] for item in cfg_signature]
    label_set = set(labels)
    succ_map: dict[str, set[str]] = {}
    for label, op_name, raw_targets in cfg_signature:
        if op_name == "TJMP":
            targets = set(raw_targets[:1])
        elif op_name == "TBR3":
            targets = set(raw_targets)
        else:
            targets = set()
        targets.intersection_update(label_set)
        succ_map[label] = targets

    entry = cfg_signature[0][0]
    visited: set[str] = {entry}
    postorder: list[str] = []
    stack: list[tuple[str, list[str], int]] = [(entry, sorted(succ_map[entry]), 0)]
    while stack:
        current, neighbors, idx = stack[-1]
        if idx < len(neighbors):
            stack[-1] = (current, neighbors, idx + 1)
            nxt = neighbors[idx]
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, sorted(succ_map[nxt]), 0))
        else:
            stack.pop()
            postorder.append(current)

    rpo_labels = list(reversed(postorder))
    n_reach = len(rpo_labels)
    rpo_idx = {label: i for i, label in enumerate(rpo_labels)}

    succs_r = [
        sorted(rpo_idx[s] for s in succ_map[label] if s in rpo_idx)
        for label in rpo_labels
    ]
    preds_r: list[list[int]] = [[] for _ in range(n_reach)]
    for u, s_list in enumerate(succs_r):
        for v in s_list:
            preds_r[v].append(u)

    all_mask = (1 << n_reach) - 1
    dom = [all_mask] * n_reach
    dom[0] = 1
    changed = True
    while changed:
        changed = False
        for i in range(1, n_reach):
            preds = preds_r[i]
            if preds:
                common = all_mask
                for p in preds:
                    common &= dom[p]
            else:
                common = 0
            updated = (1 << i) | common
            if updated != dom[i]:
                dom[i] = updated
                changed = True

    loops_by_header: dict[int, int] = {}
    for tail in range(n_reach):
        tail_dom = dom[tail]
        for header in succs_r[tail]:
            if not ((tail_dom >> header) & 1):
                continue
            loop_mask = loops_by_header.get(header, 0) | (1 << header) | (1 << tail)
            worklist = [tail]
            while worklist:
                current = worklist.pop()
                for predecessor in preds_r[current]:
                    p_bit = 1 << predecessor
                    if not (loop_mask & p_bit) and ((dom[predecessor] >> header) & 1):
                        loop_mask |= p_bit
                        worklist.append(predecessor)
            loops_by_header[header] = loop_mask

    depth_counts = [0] * n_reach
    for loop_mask in loops_by_header.values():
        mask = loop_mask
        while mask:
            lsb = mask & -mask
            depth_counts[lsb.bit_length() - 1] += 1
            mask ^= lsb

    items = tuple((rpo_labels[i], d) for i, d in enumerate(depth_counts) if d > 0)
    return items, frozenset(lbl for lbl, _ in items)


def _cfg_signature(function: AssemblyFunction) -> tuple[tuple[str, str | None, tuple[str, ...]], ...]:
    sig: list[tuple[str, str | None, tuple[str, ...]]] = []
    for block in function.blocks:
        if block.instructions:
            terminator = block.instructions[-1]
            if terminator.opcode is AssemblyOpcode.TJMP:
                sig.append((block.label, "TJMP", terminator.labels[:1]))
                continue
            if terminator.opcode is AssemblyOpcode.TBR3:
                sig.append((block.label, "TBR3", terminator.labels))
                continue
        sig.append((block.label, None, ()))
    return tuple(sig)


def natural_loop_depths(function: AssemblyFunction) -> dict[str, int]:
    """Return natural loop nesting depth per block label (unique loop headers)."""
    if not function.blocks:
        return {}
    items, _ = _cached_loop_analysis(_cfg_signature(function))
    return dict(items)


def natural_loop_block_labels(function: AssemblyFunction) -> frozenset[str]:
    """Return blocks in natural loops, using CFG reachability and dominance."""
    if not function.blocks:
        return frozenset()
    _, labels = _cached_loop_analysis(_cfg_signature(function))
    return labels


@dataclass(frozen=True, slots=True)
class BudgetSegment:
    function: str
    block: str
    first_instruction_index: int
    last_instruction_index: int
    instruction_indexes: tuple[int, ...]
    logical_weight: int
    barrier_type: str


@dataclass(frozen=True, slots=True)
class FunctionBudgetPlan:
    function: str
    logical_instruction_count: int
    segments: tuple[BudgetSegment, ...]


def _barrier_type(instruction: AssemblyInstruction) -> str | None:
    opcode = instruction.opcode
    if opcode is AssemblyOpcode.TCALL:
        if instruction.callee in BITWISE_INTRINSIC_SIGNATURES or instruction.callee == "sqrt":
            return None
        return "call"
    if opcode in {AssemblyOpcode.TBR3, AssemblyOpcode.TJMP}:
        return "branch"
    if opcode is AssemblyOpcode.TRET:
        return "return"
    return None


def plan_budget_segments(function: AssemblyFunction) -> FunctionBudgetPlan:
    """Partition validated Assembly instructions without crossing barriers."""

    segments: list[BudgetSegment] = []
    logical_instruction_count = 0
    if function.external:
        return FunctionBudgetPlan(function.name, 0, ())

    for block in function.blocks:
        instructions = block.instructions
        logical_instruction_count += len(instructions)
        start = 0
        for index, instruction in enumerate(instructions):
            barrier = _barrier_type(instruction)
            if barrier is None:
                continue
            indexes = tuple(range(start, index + 1))
            segments.append(
                BudgetSegment(
                    function.name,
                    block.label,
                    start,
                    index,
                    indexes,
                    len(indexes),
                    barrier,
                )
            )
            start = index + 1
        if start < len(instructions):
            indexes = tuple(range(start, len(instructions)))
            segments.append(
                BudgetSegment(
                    function.name,
                    block.label,
                    start,
                    len(instructions) - 1,
                    indexes,
                    len(indexes),
                    "block-end",
                )
            )

    return FunctionBudgetPlan(
        function.name,
        logical_instruction_count,
        tuple(segments),
    )


def budget_plan_diagnostics(
    function: AssemblyFunction,
    *,
    max_instructions: int,
    minimum_fast_segment_weight: int = MIN_FAST_SEGMENT_WEIGHT,
) -> dict[str, object]:
    if isinstance(max_instructions, bool) or not isinstance(max_instructions, int):
        raise TypeError("max_instructions must be an integer")
    if max_instructions < 1:
        raise ValueError("max_instructions must be at least 1")
    if minimum_fast_segment_weight < 1:
        raise ValueError("minimum fast segment weight must be positive")

    plan = plan_budget_segments(function)
    weights = [segment.logical_weight for segment in plan.segments]

    def is_fast_eligible(segment: BudgetSegment) -> bool:
        return (
            segment.logical_weight >= minimum_fast_segment_weight
            and segment.logical_weight <= max_instructions
        )

    fast_segments = [
        segment for segment in plan.segments if is_fast_eligible(segment)
    ]
    histogram: dict[int, int] = {}
    for weight in weights:
        histogram[weight] = histogram.get(weight, 0) + 1

    return {
        "logical_instruction_count": plan.logical_instruction_count,
        "segment_count": len(plan.segments),
        "fast_segment_count": len(fast_segments),
        "scalar_sites": sum(
            segment.logical_weight
            for segment in plan.segments
            if not is_fast_eligible(segment)
        ),
        "max_segment_weight": max(weights, default=0),
        "mean_segment_weight": (
            sum(weights) / len(weights) if weights else 0.0
        ),
        "median_segment_weight": median(weights) if weights else 0,
        "segment_weight_histogram": [
            {"weight": weight, "segments": histogram[weight]}
            for weight in sorted(histogram)
        ],
        "call_barriers": sum(
            segment.barrier_type == "call" for segment in plan.segments
        ),
        "branch_barriers": sum(
            segment.barrier_type == "branch" for segment in plan.segments
        ),
        "return_barriers": sum(
            segment.barrier_type == "return" for segment in plan.segments
        ),
        "other_barriers": 0,
        "segments": [
            {
                "function": segment.function,
                "block": segment.block,
                "first_instruction_index": segment.first_instruction_index,
                "last_instruction_index": segment.last_instruction_index,
                "instruction_indexes": list(segment.instruction_indexes),
                "logical_weight": segment.logical_weight,
                "barrier_type": segment.barrier_type,
                "fast_path_eligible": is_fast_eligible(segment),
            }
            for segment in plan.segments
        ],
    }
