"""End-to-end orchestration for the S3 bootstrap toolchain."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING

from . import ast
from .assembly import ASSEMBLY_FORMAT_VERSION, AssemblyProgram
from .backends._hosted_execution import _execute_hosted_assembly
from .codegen import generate_assembly
from .compilation_context import CompilationContext
from .emulator import DEFAULT_MAX_FRAMES, DEFAULT_MAX_INSTRUCTIONS
from .generics import specialize_generic_functions
from .ir import IRProgram
from .lexer import SyntaxMode, Token, tokenize
from .lowering import lower
from .optimizer import OptimizationLevel, optimize_dynamic_ir, optimize_ir
from .parser import parse_tokens
from .semantic import SemanticModel, analyze

if TYPE_CHECKING:
    from .async_frontend import AsyncStateMachinePlan, AsyncSuspensionPoint
    from .async_ir import AsyncIRProgram
    from .async_language import AsyncAction, AsyncExecutableProgram, AsyncLanguageSyntax
    from .module_compilation import SourceCollection
    from .predictive_verifier import TransformationCertificate

_IR_FORMAT_VERSION_CACHED: str | None = None
_ASYNC_SOURCE_TOKENS = ("async", "await", "Future", "select")


def _ir_format_version() -> str:
    global _IR_FORMAT_VERSION_CACHED
    if _IR_FORMAT_VERSION_CACHED is None:
        try:
            from .ir_serialization import IR_FORMAT_VERSION
            _IR_FORMAT_VERSION_CACHED = IR_FORMAT_VERSION
        except ImportError:
            _IR_FORMAT_VERSION_CACHED = "0.6.0"
    return _IR_FORMAT_VERSION_CACHED


@dataclass(frozen=True, slots=True)
class _EmptyAsyncSyntax:
    functions: tuple[object, ...] = ()
    awaits: tuple[object, ...] = ()
    futures: tuple[object, ...] = ()
    source_sha256: str = ""

    @property
    def async_function_names(self) -> frozenset[str]:
        return frozenset()

    @property
    def await_call_offsets(self) -> frozenset[int]:
        return frozenset()


_EMPTY_ASYNC_SYNTAX = _EmptyAsyncSyntax()


def _source_may_use_async(source: str) -> bool:
    return any(token in source for token in _ASYNC_SOURCE_TOKENS)


def resolve_predictive_exact_flag(predictive_exact: bool | None = None) -> bool:
    """Resolve explicit opt-in predictive compiler optimization flag (default OFF)."""
    if predictive_exact is not None:
        return bool(predictive_exact)
    raw = os.environ.get("PREDICTIVE_EXACT_OPTIMIZATION", "").strip().upper()
    return raw in {"ON", "1", "TRUE", "YES"}


@dataclass(frozen=True, slots=True)
class CompilationResult:
    tokens: tuple[Token, ...]
    ast: ast.Program
    semantic_model: SemanticModel
    ir: IRProgram | None
    assembly: AssemblyProgram | None
    async_syntax: object = field(default_factory=lambda: _EMPTY_ASYNC_SYNTAX)
    async_state_machines: tuple[object, ...] = ()
    async_ir: object | None = None
    predictive_certificates: tuple[object, ...] = ()
    predictive_lowered_functions: tuple[str, ...] = ()

    def require_ordinary_artifacts(self) -> tuple[IRProgram, AssemblyProgram]:
        if self.ir is None or self.assembly is None:
            raise RuntimeError(
                "ordinary execution artifact is unavailable for a compilation containing async select"
            )
        return self.ir, self.assembly

    @property
    def assembly_text(self) -> str:
        _, assembly = self.require_ordinary_artifacts()
        return assembly.render()


COMPILATION_CACHE_VERSION = "1.8.0"


@dataclass(frozen=True, slots=True)
class CompilationCacheInfo:
    hits: int
    misses: int
    max_entries: int
    current_entries: int


@dataclass(frozen=True, slots=True)
class _CompilationCacheKey:
    cache_version: str
    ir_version: str
    assembly_version: str
    source_sha256: str
    optimization: str
    mode: str
    predictive_exact: bool = False
    predictive_small_t_cutoff: int | None = None
    allow_fp_reassociation: bool = False
    enable_auto_vectorize: bool = True


class CompilationCache:
    def __init__(self, max_entries: int = 128) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise TypeError("max_entries must be an integer")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[_CompilationCacheKey, CompilationResult] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def compile(
        self,
        source: str,
        optimization: OptimizationLevel | str = OptimizationLevel.O0,
        *,
        mode: SyntaxMode = SyntaxMode.V0_6,
        predictive_exact: bool | None = None,
        predictive_small_t_cutoff: int | None = None,
        allow_fp_reassociation: bool = False,
    ) -> CompilationResult:
        context = CompilationContext(
            optimization=optimization,
            mode=mode,
            predictive_exact=resolve_predictive_exact_flag(predictive_exact),
            predictive_small_t_cutoff=predictive_small_t_cutoff,
            allow_fp_reassociation=bool(allow_fp_reassociation),
        )
        key = _compilation_cache_key(source, context)
        cached = self._entries.pop(key, None)
        if cached is not None:
            self._entries[key] = cached
            self._hits += 1
            return cached
        self._misses += 1
        result = _compile_source_with_context(source, context)
        self._entries[key] = result
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return result

    def clear(self) -> None:
        self._entries.clear()
        self._hits = 0
        self._misses = 0

    def info(self) -> CompilationCacheInfo:
        return CompilationCacheInfo(self._hits, self._misses, self._max_entries, len(self._entries))


def _compilation_cache_key(source: str, context: CompilationContext) -> _CompilationCacheKey:
    optimization = OptimizationLevel.parse(context.optimization)
    if not isinstance(context.mode, SyntaxMode):
        raise TypeError("mode must be a SyntaxMode")
    return _CompilationCacheKey(
        COMPILATION_CACHE_VERSION,
        _ir_format_version(),
        ASSEMBLY_FORMAT_VERSION,
        sha256(source.encode("utf-8")).hexdigest(),
        optimization.value,
        context.mode.value,
        bool(context.predictive_exact),
        context.predictive_small_t_cutoff,
        bool(context.allow_fp_reassociation),
        bool(context.enable_auto_vectorize),
    )


def compile_source(
    source: str,
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    mode: SyntaxMode = SyntaxMode.V0_6,
    predictive_exact: bool | None = None,
    predictive_small_t_cutoff: int | None = None,
    allow_fp_reassociation: bool = False,
    enable_auto_vectorize: bool = True,
) -> CompilationResult:
    context = CompilationContext(
        optimization=optimization,
        mode=mode,
        predictive_exact=resolve_predictive_exact_flag(predictive_exact),
        predictive_small_t_cutoff=predictive_small_t_cutoff,
        allow_fp_reassociation=bool(allow_fp_reassociation),
        enable_auto_vectorize=bool(enable_auto_vectorize),
    )
    return _compile_source_with_context(source, context)


def compile_sources(
    sources: SourceCollection,
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    entry_module: str = "main",
    mode: SyntaxMode = SyntaxMode.V0_6,
    allow_fp_reassociation: bool = False,
) -> CompilationResult:
    context = CompilationContext(
        optimization=optimization,
        mode=mode,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    from .async_ir import lower_executable_async_ir
    from .async_modules import prepare_async_modules
    from .async_specialization import specialize_async_executable
    from .module_compilation import prepare_module_compilation

    raw_items = sources.items() if isinstance(sources, Mapping) else sources
    materialized = tuple(raw_items)
    async_preparation = prepare_async_modules(materialized, entry_module=entry_module, mode=context.mode)
    plan = prepare_module_compilation(async_preparation.core_sources, entry_module=entry_module, mode=context.mode)
    syntax_tree = specialize_generic_functions(plan.program)
    semantic_model = analyze(syntax_tree)
    executable = specialize_async_executable(async_preparation.executable)
    ordinary_ir_available = not _contains_async_select(executable)
    ir_program = lower(syntax_tree, semantic_model) if ordinary_ir_available else None
    if ir_program is not None:
        optimizer = optimize_dynamic_ir if semantic_model.contains_dynamic else optimize_ir
        ir_program = optimizer(
            ir_program,
            context.optimization,
            allow_fp_reassociation=context.allow_fp_reassociation,
        )
    assembly_program = (
        generate_assembly(
            ir_program,
            allow_fp_reassociation=context.allow_fp_reassociation,
        )
        if ir_program is not None
        else None
    )
    return CompilationResult(
        plan.tokens,
        syntax_tree,
        semantic_model,
        ir_program,
        assembly_program,
        _combined_module_syntax(async_preparation.parsed_sources),
        _compat_state_plans(executable),
        lower_executable_async_ir(executable),
    )


def _compile_source_with_context(
    source: str,
    context: CompilationContext,
    *,
    preserve_memory_observability: bool = False,
) -> CompilationResult:
    if _source_may_use_async(source):
        from .async_ir import lower_executable_async_ir
        from .async_language import lower_async_language_program, parse_async_language_source
        from .async_specialization import specialize_async_executable
        from .async_validation import validate_async_language_semantics

        parsed = parse_async_language_source(source, mode=context.mode)
        validate_async_language_semantics(parsed)
        executable = specialize_async_executable(lower_async_language_program(parsed))
        async_state_machines = _compat_state_plans(executable)
        async_ir = lower_executable_async_ir(executable)
        tokens = parsed.tokens
        raw_program = parsed.program
        async_syntax = parsed.syntax
        ordinary_ir_available = not _contains_async_select(executable)
    else:
        tokens = tokenize(source, mode=context.mode)
        raw_program = parse_tokens(tokens, mode=context.mode)
        async_syntax = _EMPTY_ASYNC_SYNTAX
        async_state_machines = ()
        async_ir = None
        ordinary_ir_available = True
    syntax_tree = specialize_generic_functions(raw_program)
    semantic_model = analyze(syntax_tree)
    ir_program = lower(syntax_tree, semantic_model) if ordinary_ir_available else None
    predictive_certs: tuple[object, ...] = ()
    predictive_lowered: tuple[str, ...] = ()
    if ir_program is not None:
        if semantic_model.contains_dynamic:
            ir_program = optimize_dynamic_ir(
                ir_program,
                context.optimization,
                allow_fp_reassociation=context.allow_fp_reassociation,
                enable_auto_vectorize=context.enable_auto_vectorize,
            )
        else:
            ir_program = optimize_ir(
                ir_program,
                context.optimization,
                preserve_memory_observability=preserve_memory_observability,
                allow_fp_reassociation=context.allow_fp_reassociation,
                enable_auto_vectorize=context.enable_auto_vectorize,
                unroll_small_loops=not context.predictive_exact,
            )
            if context.predictive_exact:
                from .predictive_native_lowering import apply_predictive_native_lowering

                lowering_report = apply_predictive_native_lowering(
                    ir_program,
                    source_text=source,
                    small_t_cutoff=context.predictive_small_t_cutoff,
                    allow_fp_reassociation=context.allow_fp_reassociation,
                    allow_quasi_polynomial_parity=True,
                    allow_general_quasi_polynomials=True,
                    allow_arbitrary_quasi_polynomials=True,
                )
                ir_program = lowering_report.module
                predictive_certs = lowering_report.certificates
                predictive_lowered = lowering_report.lowered_functions
    assembly_program = (
        generate_assembly(
            ir_program,
            allow_fp_reassociation=context.allow_fp_reassociation,
        )
        if ir_program is not None
        else None
    )
    return CompilationResult(
        tokens,
        syntax_tree,
        semantic_model,
        ir_program,
        assembly_program,
        async_syntax,
        async_state_machines,
        async_ir,
        predictive_certificates=predictive_certs,
        predictive_lowered_functions=predictive_lowered,
    )


def run_source_with_buffer_capture(
    source: str,
    entry: str = "main",
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    mode: SyntaxMode = SyntaxMode.V0_6,
) -> tuple[int, list[dict[int, list[int | None]]]]:
    compilation = _compile_source_with_context(
        source,
        CompilationContext(
            optimization=optimization,
            mode=mode,
        ),
        preserve_memory_observability=True,
    )
    return _run_compilation_with_buffer_capture(
        compilation,
        entry,
        optimization=optimization,
        max_frames=max_frames,
        max_instructions=max_instructions,
    )


def _run_compilation_with_buffer_capture(
    compilation: CompilationResult,
    entry: str = "main",
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
) -> tuple[int, list[dict[int, list[int | None]]]]:
    """Execute an already-compiled program with the same capture semantics."""
    async_value = _run_async_entry(compilation, entry, max_instructions=max_instructions)
    if async_value is not None:
        return async_value, []
    ir, assembly = compilation.require_ordinary_artifacts()
    if compilation.semantic_model.contains_references or compilation.semantic_model.contains_dynamic:
        from .ir_emulator import execute_ir
        return execute_ir(ir, entry, optimization), []
    from .backends.registry import create_builtin_backend_registry
    provider = create_builtin_backend_registry().get_hosted_execution("hosted-emulator")
    capture: list[dict[int, list[int | None]]] = []
    result = provider.execute(assembly, entry, max_frames=max_frames, max_instructions=max_instructions, max_memory_trits=3**8, capture_memory=capture)
    return result, capture


def run_source(
    source: str,
    entry: str = "main",
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    mode: SyntaxMode = SyntaxMode.V0_6,
) -> int:
    compilation = compile_source(source, optimization, mode=mode)
    async_value = _run_async_entry(compilation, entry, max_instructions=max_instructions)
    if async_value is not None:
        return async_value
    ir, assembly = compilation.require_ordinary_artifacts()
    if compilation.semantic_model.contains_references or compilation.semantic_model.contains_dynamic:
        from .ir_emulator import execute_ir
        return execute_ir(ir, entry, optimization)
    return _execute_hosted_assembly(assembly, entry, max_frames=max_frames, max_instructions=max_instructions)


def _run_async_entry(compilation: CompilationResult, entry: str, *, max_instructions: int) -> int | None:
    program = compilation.async_ir
    executable = None if program is None else program.executable(entry)
    if program is None or executable is None or not executable.async_function:
        return None
    from .async_ir import AsyncIRPollKind, execute_async_program

    result = execute_async_program(program, entry, max_polls=max(1, min(int(max_instructions), 100_000)))
    if result.kind is not AsyncIRPollKind.READY:
        raise RuntimeError(f"async execution failed: {result.error or result.kind.value}")
    if isinstance(result.value, bool) or not isinstance(result.value, int):
        raise RuntimeError("S3 async entry must produce an integer scalar result")
    return result.value


def _compat_state_plans(executable: AsyncExecutableProgram) -> tuple[AsyncStateMachinePlan, ...]:
    from .async_frontend import AsyncStateMachinePlan, AsyncSuspensionPoint

    result: list[AsyncStateMachinePlan] = []
    for function in executable.functions:
        if not function.async_function:
            continue
        await_actions = tuple(_iter_suspension_actions(function.actions))
        points = tuple(
            AsyncSuspensionPoint(index, action.source_offset, _suspension_callee(action), f"suspended_{index}", f"running_{index + 1}")
            for index, action in enumerate(await_actions)
        )
        states: list[str] = ["created", "running_0"]
        for point in points:
            states.extend((point.suspended_state, point.resume_state))
        states.extend(("completed", "failed", "cancelled"))
        result.append(AsyncStateMachinePlan(function.name, function.frame_slots, points, tuple(states)))
    return tuple(result)


def _is_await_action(action: AsyncAction) -> bool:
    from .async_language import AsyncActionKind

    return action.kind in {AsyncActionKind.AWAIT_CALL, AsyncActionKind.AWAIT_FUTURE, AsyncActionKind.SELECT} or (action.kind is AsyncActionKind.DISCARD and (action.callee is not None or action.source_future is not None))


def _suspension_callee(action: AsyncAction) -> str:
    from .async_language import AsyncActionKind

    if action.kind is AsyncActionKind.SELECT:
        return "select"
    return action.callee or action.source_future or "Future"


def _contains_async_select(executable: AsyncExecutableProgram) -> bool:
    from .async_language import AsyncActionKind

    def contains(actions: tuple[AsyncAction, ...]) -> bool:
        for action in actions:
            if action.kind is AsyncActionKind.SELECT:
                return True
            if any(contains(arm.actions) for arm in action.select_arms):
                return True
        return False

    return any(contains(function.actions) for function in executable.functions)


def _iter_suspension_actions(actions: tuple[AsyncAction, ...]):
    for action in actions:
        if _is_await_action(action):
            yield action
        for arm in action.select_arms:
            yield from _iter_suspension_actions(arm.actions)


def _combined_module_syntax(parsed_sources) -> AsyncLanguageSyntax:
    from .async_language import AsyncLanguageSyntax

    functions, awaits, futures, hashes = [], [], [], []
    for _path, parsed in parsed_sources:
        functions.extend(parsed.syntax.functions)
        awaits.extend(parsed.syntax.awaits)
        futures.extend(parsed.syntax.futures)
        hashes.append(parsed.syntax.source_sha256)
    digest = sha256("\n".join(hashes).encode("ascii")).hexdigest() if hashes else ""
    return AsyncLanguageSyntax(tuple(functions), tuple(awaits), tuple(futures), digest)
