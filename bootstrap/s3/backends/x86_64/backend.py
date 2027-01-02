"""Public boundary for validated S3 Assembly native generation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ...assembly import AssemblyProgram, AssemblyType
from ...assembly_verifier import AssemblyVerifier
from ...emulator import DEFAULT_MAX_FRAMES, DEFAULT_MAX_INSTRUCTIONS, DEFAULT_MAX_MEMORY_TRITS
from .diagnostics import NativeBackendError
from .emitter import X8664Emitter
from .instruction_budget import (
    InstructionBudgetMode,
    parse_instruction_budget_mode,
)
from .experimental_policy import (
    ExperimentalNativePolicyMode,
    parse_experimental_native_policy_mode,
)
from .native_policy import (
    NativeCodegenPolicy,
    NativePolicyDecision,
    NativePolicySummary,
    parse_native_codegen_policy,
    _index_register,
    resolve_native_policies,
    summarize_native_policy,
)

NATIVE_MAX_INSTRUCTIONS = (1 << 64) - 1
SCIENTIFIC_MAX_INSTRUCTIONS = 50_000_000


@dataclass(frozen=True, slots=True)
class X8664Backend:
    max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS
    max_frames: int = DEFAULT_MAX_FRAMES
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS
    # Native code keeps eligible values location-flexible by default.  The
    # explicit False mode remains available for stack-backed diagnostics and
    # conservative compatibility probes.
    register_allocation: bool = True
    experimental_mode: ExperimentalNativePolicyMode | str | None = field(
        default=None,
        kw_only=True,
    )
    native_policy: NativeCodegenPolicy | str | None = field(
        default=None,
        kw_only=True,
    )
    instruction_budget_mode: InstructionBudgetMode | str | None = field(
        default=None,
        kw_only=True,
    )
    enable_hp02: bool | None = field(default=None, kw_only=True)
    enable_hp03: bool | None = field(default=None, kw_only=True)
    enable_hp10: bool | None = field(default=None, kw_only=True)
    selective_hp_cost_model: bool = field(default=False, kw_only=True)
    experimental_hoist_constants_mode: str = field(default="off", kw_only=True)
    experimental_asm_peephole_v14: bool = field(default=False, kw_only=True)
    experimental_slice_bounds_reuse_v15: bool = field(default=False, kw_only=True)
    experimental_slice_interval_v16: bool = field(default=False, kw_only=True)
    experimental_dynamic_interval_v17: bool = field(default=False, kw_only=True)
    experimental_auto_guard_v18: bool = field(default=False, kw_only=True)
    prune_unused_runtime: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.experimental_auto_guard_v18) is not bool:
            raise TypeError("experimental_auto_guard_v18 must be a bool")
        if type(self.experimental_dynamic_interval_v17) is not bool:
            raise TypeError("experimental_dynamic_interval_v17 must be a bool")
        if type(self.experimental_slice_interval_v16) is not bool:
            raise TypeError("experimental_slice_interval_v16 must be a bool")
        if type(self.experimental_slice_bounds_reuse_v15) is not bool:
            raise TypeError("experimental_slice_bounds_reuse_v15 must be a bool")
        if type(self.experimental_asm_peephole_v14) is not bool:
            raise TypeError("experimental_asm_peephole_v14 must be a bool")
        if self.experimental_hoist_constants_mode not in {"off", "all", "pressure-bounded"}:
            raise ValueError(
                "experimental_hoist_constants_mode must be 'off', 'all', or 'pressure-bounded'"
            )
        if self.native_policy is not None and self.experimental_mode is not None:
            raise ValueError(
                "native_policy and experimental_mode cannot both be set"
            )
        if self.experimental_mode is not None:
            legacy = parse_experimental_native_policy_mode(self.experimental_mode)
            policy = (
                NativeCodegenPolicy.BASELINE
                if legacy is ExperimentalNativePolicyMode.OFF
                else NativeCodegenPolicy.COMPACT_EA
            )
            object.__setattr__(self, "experimental_mode", legacy)
        else:
            policy = parse_native_codegen_policy(self.native_policy)
        object.__setattr__(self, "native_policy", policy)
        object.__setattr__(
            self,
            "instruction_budget_mode",
            parse_instruction_budget_mode(self.instruction_budget_mode),
        )

    def generate(self, program: AssemblyProgram) -> str:
        if isinstance(self.max_instructions, bool) or not isinstance(self.max_instructions, int):
            raise TypeError("max_instructions must be an integer")
        if self.max_frames < 1:
            raise NativeBackendError("max_frames must be at least 1")
        if self.max_instructions < 1:
            raise NativeBackendError("max_instructions must be at least 1")
        if self.max_instructions > NATIVE_MAX_INSTRUCTIONS:
            raise NativeBackendError(f"max_instructions exceeds physical 64-bit limit of {NATIVE_MAX_INSTRUCTIONS}")
        AssemblyVerifier(max_memory_trits=self.max_memory_trits).validate(
            program,
            entry="main",
        )
        main = next(function for function in program.functions if function.name == "main")
        if main.return_type is AssemblyType.STRING:
            raise NativeBackendError(
                "native entry function 'main' cannot return string"
            )
        if main.return_type in {AssemblyType.BYTES, AssemblyType.TEXT, AssemblyType.VECTOR}:
            raise NativeBackendError(
                "native entry function 'main' cannot return a dynamic value"
            )
        if main.return_type is AssemblyType.F64:
            raise NativeBackendError(
                "native entry function 'main' cannot return f64 until the "
                "standalone runtime provides decimal float output"
            )
        if main.result_width != 1:
            raise NativeBackendError(
                "native entry function 'main' must return one result cell"
            )
        hp10_by_function: dict[str, bool] | None = None
        if self.register_allocation:
            program, hp10_by_function = self._apply_hp_passes(program)
        compact_ea_by_function = None
        if self.native_policy is NativeCodegenPolicy.COMPACT_EA:
            selections = self._resolved_native_policy_decisions(program)
            compact_ea_by_function = {
                name: decision.applied
                for name, decision in selections.items()
            }
        assembly = X8664Emitter(
            program,
            max_frames=self.max_frames,
            max_instructions=self.max_instructions,
            register_allocation=self.register_allocation,
            compact_ea_by_function=compact_ea_by_function,
            instruction_budget_mode=self.instruction_budget_mode,
            hp10_by_function=(
                None if self.enable_hp10 is None else hp10_by_function
            ),
            prune_unused_runtime=self.prune_unused_runtime,
        ).emit()
        return self._maybe_optimize_generated_asm_v14(assembly)

    def _maybe_optimize_generated_asm_v14(self, asm: str) -> str:
        if not self.experimental_asm_peephole_v14:
            return asm
        from .asm_peephole_v14 import optimize_s3_asm_v14
        optimized, _ = optimize_s3_asm_v14(asm)
        return optimized

    def _apply_hp_passes(
        self, program: AssemblyProgram
    ) -> tuple[AssemblyProgram, dict[str, bool]]:
        # Preserve the proven main-branch native default. Every newly
        # integrated HP/loop/interval rewrite is research opt-in; merely
        # constructing X8664Backend() must not silently change source
        # logical budgets, ABI, or frozen native-assembly contracts.
        hp_requested = any(
            value is True
            for value in (self.enable_hp02, self.enable_hp03, self.enable_hp10)
        )
        experimental_requested = any((
            self.experimental_slice_bounds_reuse_v15,
            self.experimental_slice_interval_v16,
            self.experimental_dynamic_interval_v17,
            self.experimental_auto_guard_v18,
        ))
        if not (
            hp_requested
            or self.selective_hp_cost_model
            or self.experimental_hoist_constants_mode != "off"
            or experimental_requested
        ):
            return program, {}

        from .cost_model import evaluate_function_cost_model
        from .licm import (
            hoist_f64_body_invariants,
            hoist_loop_invariants_in_function,
            hoist_pressure_bounded_constants,
        )
        from .loop_bounds import eliminate_loop_bounds_checks_in_function
        from .peephole import optimize_post_hp_function
        from .scalar_promotion import promote_function_scalars

        hp10_by_function: dict[str, bool] = {}
        new_functions = []
        for fn in program.functions:
            if self.selective_hp_cost_model:
                decision = evaluate_function_cost_model(fn)
                use_hp02 = decision.apply_hp02 if self.enable_hp02 is None else self.enable_hp02
                use_hp03 = decision.apply_hp03 if self.enable_hp03 is None else self.enable_hp03
                use_hp10 = decision.apply_hp10 if self.enable_hp10 is None else self.enable_hp10
            else:
                decision = None
                use_hp02 = False if self.enable_hp02 is None else self.enable_hp02
                use_hp03 = False if self.enable_hp03 is None else self.enable_hp03
                use_hp10 = False if self.enable_hp10 is None else self.enable_hp10

            updated = eliminate_loop_bounds_checks_in_function(fn) if use_hp03 else fn
            if not use_hp03 and self.enable_hp03 is None and self.selective_hp_cost_model:
                # Specialize small inner vector loops when global spill/block gates skipped outer versioning
                inner_hp03 = eliminate_loop_bounds_checks_in_function(fn, max_loop_blocks=16)
                if inner_hp03 is not fn:
                    updated = inner_hp03
            if use_hp02:
                updated = promote_function_scalars(updated)
            if self.experimental_hoist_constants_mode == "all":
                updated, _ = hoist_loop_invariants_in_function(
                    updated,
                    hoist_constants=True,
                    hoist_body_constants=True,
                )
            elif self.experimental_hoist_constants_mode == "pressure-bounded":
                updated, _ = hoist_loop_invariants_in_function(
                    updated,
                    hoist_constants=False,
                )
                updated, _ = hoist_pressure_bounded_constants(updated)
            else:
                updated, _ = hoist_loop_invariants_in_function(
                    updated,
                    hoist_constants=False,
                )
            if self.selective_hp_cost_model:
                updated, _ = hoist_f64_body_invariants(updated)
            if updated is not fn:
                updated = optimize_post_hp_function(updated)
            if self.register_allocation and self.experimental_slice_bounds_reuse_v15:
                from .slice_bounds_reuse_v15 import reuse_proven_slice_load_bounds_v15
                updated, _ = reuse_proven_slice_load_bounds_v15(updated)
            if self.register_allocation and self.experimental_slice_interval_v16:
                from .slice_interval_v16 import prove_slice_intervals_v16
                updated, _ = prove_slice_intervals_v16(updated)
            if self.register_allocation and self.experimental_dynamic_interval_v17:
                from .dynamic_interval_v17 import prove_dynamic_intervals_v17
                updated, _ = prove_dynamic_intervals_v17(updated)
            if self.register_allocation and self.experimental_auto_guard_v18:
                from .auto_guard_v18 import version_stencil_with_auto_guard_v18
                updated, _ = version_stencil_with_auto_guard_v18(updated)
            if self.selective_hp_cost_model and self.enable_hp10 is None and not use_hp10:
                post_decision = evaluate_function_cost_model(updated)
                if post_decision.apply_hp10 or (
                    post_decision.metrics.get("spills", 99) <= 16
                    and post_decision.metrics.get("loop_slice_loads", 0) >= 1
                ):
                    use_hp10 = True
            hp10_by_function[fn.name] = use_hp10
            new_functions.append(updated)
        return replace(program, functions=tuple(new_functions)), hp10_by_function

    def explain_native_policy(self, program: AssemblyProgram) -> NativePolicySummary:
        """Return deterministic per-function policy decisions for observability."""

        return summarize_native_policy(
            program.functions,
            self.native_policy,
            decisions=self._resolved_native_policy_decisions(program),
        )

    def _resolved_native_policy_decisions(
        self,
        program: AssemblyProgram,
    ) -> dict[str, NativePolicyDecision]:
        decisions = resolve_native_policies(program.functions, self.native_policy)
        if self.native_policy is not NativeCodegenPolicy.COMPACT_EA:
            return decisions
        from .allocation import analyze_allocation
        from .residence import analyze_cross_block_residence

        for function in program.functions:
            decision = decisions[function.name]
            if not decision.applied:
                continue
            plan = (
                analyze_allocation(function)
                if self.register_allocation
                else analyze_cross_block_residence(function)
            )
            for instruction in function.instructions:
                index_register = _index_register(instruction)
                if index_register is None:
                    continue
                physical = plan.physical_register(index_register)
                if physical is None or physical in {"rax", "r10", "r11"}:
                    decisions[function.name] = replace(
                        decision,
                        effective_policy=NativeCodegenPolicy.BASELINE,
                        applied=False,
                        reason=(
                            "compact_ea_fallback:"
                            "physical_index_residence_not_proven"
                        ),
                    )
                    break
        return decisions

    def _generate_ffi(
        self,
        program: AssemblyProgram,
        *,
        recoverable_error_handler: str | None = None,
    ) -> str:
        hp10_by_function: dict[str, bool] | None = None
        original_block_labels={
            fn.name:frozenset(b.label for b in fn.blocks)
            for fn in program.functions
        }
        if self.register_allocation:
            program, hp10_by_function = self._apply_hp_passes(program)
        # Trust ONLY guard blocks created by this backend invocation.
        # Untrusted user-supplied Assembly labels cannot remove a
        # logical instruction-budget charge or rewrite diagnostics.
        v18_guards={}
        if self.experimental_auto_guard_v18:
            for fn in program.functions:
                new_guards=frozenset(
                    b.label for b in fn.blocks
                    if b.label.startswith((
                        "__v18_autoguard_entry",
                        "__v18_autoguard_preheader",
                    ))
                    and b.label not in original_block_labels.get(fn.name,frozenset())
                    and len(b.instructions)==3
                    and tuple(i.opcode.name for i in b.instructions)==(
                        "TCONST","TREL","TBR3",
                    )
                    and b.instructions[0].immediate==3
                    and b.instructions[1].immediate==5
                )
                if new_guards:
                    v18_guards[fn.name]=new_guards
        assembly = X8664Emitter(
            program,
            max_frames=self.max_frames,
            max_instructions=self.max_instructions,
            register_allocation=self.register_allocation,
            include_standalone_entry=False,
            recoverable_error_handler=recoverable_error_handler,
            instruction_budget_mode=self.instruction_budget_mode,
            trusted_auto_guard_blocks=v18_guards,
            hp10_by_function=(
                None if self.enable_hp10 is None else hp10_by_function
            ),
            prune_unused_runtime=self.prune_unused_runtime,
            compact_ea_by_function=(
                {
                    name: decision.applied
                    for name, decision in self._resolved_native_policy_decisions(
                        program
                    ).items()
                }
                if self.native_policy is NativeCodegenPolicy.COMPACT_EA
                else None
            ),
        ).emit()
        return self._maybe_optimize_generated_asm_v14(assembly)

    @classmethod
    def scientific(
        cls,
        *,
        max_instructions: int = SCIENTIFIC_MAX_INSTRUCTIONS,
        instruction_budget_mode: InstructionBudgetMode | str = InstructionBudgetMode.LOOP_HYBRID,
        experimental_asm_peephole_v14: bool = False,
        experimental_slice_bounds_reuse_v15: bool = False,
        experimental_slice_interval_v16: bool = False,
        experimental_dynamic_interval_v17: bool = False,
        experimental_auto_guard_v18: bool = False,
    ) -> "X8664Backend":
        """Return a native backend preset tuned for large scientific workloads."""
        return cls(
            max_instructions=max_instructions,
            register_allocation=True,
            selective_hp_cost_model=True,
            instruction_budget_mode=instruction_budget_mode,
            experimental_asm_peephole_v14=experimental_asm_peephole_v14,
            experimental_slice_bounds_reuse_v15=experimental_slice_bounds_reuse_v15,
            experimental_slice_interval_v16=experimental_slice_interval_v16,
            experimental_dynamic_interval_v17=experimental_dynamic_interval_v17,
            experimental_auto_guard_v18=experimental_auto_guard_v18,
        )


def generate_native_assembly(
    program: AssemblyProgram,
    *,
    max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    native_policy: NativeCodegenPolicy | str | None = None,
    instruction_budget_mode: InstructionBudgetMode | str | None = None,
    selective_hp_cost_model: bool = False,
) -> str:
    from .._native_assembly import _generate_native_assembly

    return _generate_native_assembly(
        program,
        max_memory_trits=max_memory_trits,
        max_frames=max_frames,
        max_instructions=max_instructions,
        native_policy=native_policy,
        instruction_budget_mode=instruction_budget_mode,
        selective_hp_cost_model=selective_hp_cost_model,
    )


def _generate_native_assembly_with_budget(
    program: AssemblyProgram,
    *,
    max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    native_policy: NativeCodegenPolicy | str | None = None,
    instruction_budget_mode: InstructionBudgetMode | str,
) -> str:
    from .._native_assembly import _generate_native_assembly

    return _generate_native_assembly(
        program,
        max_memory_trits=max_memory_trits,
        max_frames=max_frames,
        max_instructions=max_instructions,
        native_policy=native_policy,
        instruction_budget_mode=instruction_budget_mode,
    )


def generate_ffi_assembly(
    program: AssemblyProgram,
    *,
    max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    native_policy: NativeCodegenPolicy | str | None = None,
    instruction_budget_mode: InstructionBudgetMode | str | None = None,
    selective_hp_cost_model: bool = False,
    recoverable_error_handler: str | None = None,
    experimental_asm_peephole_v14: bool = False,
    experimental_slice_bounds_reuse_v15: bool = False,
    experimental_slice_interval_v16: bool = False,
    experimental_dynamic_interval_v17: bool = False,
    experimental_auto_guard_v18: bool = False,
) -> str:
    """Generate native text for an FFI artifact without entry restrictions.

    When ``recoverable_error_handler`` is supplied, generated S3 runtime traps
    jump to that assembly symbol instead of terminating the host process. The
    caller must provide a handler that unwinds to its FFI boundary.
    """

    AssemblyVerifier(max_memory_trits=max_memory_trits).validate(program)
    return X8664Backend(
        max_memory_trits=max_memory_trits,
        max_frames=max_frames,
        max_instructions=max_instructions,
        native_policy=native_policy,
        instruction_budget_mode=instruction_budget_mode,
        selective_hp_cost_model=selective_hp_cost_model,
        experimental_asm_peephole_v14=experimental_asm_peephole_v14,
        experimental_slice_bounds_reuse_v15=experimental_slice_bounds_reuse_v15,
        experimental_slice_interval_v16=experimental_slice_interval_v16,
        experimental_dynamic_interval_v17=experimental_dynamic_interval_v17,
        experimental_auto_guard_v18=experimental_auto_guard_v18,
    )._generate_ffi(
        program,
        recoverable_error_handler=recoverable_error_handler,
    )
