"""Explicit-frame emulator for typed, labelled S3 Assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .diagnostics import DiagnosticCategory, DiagnosticCode
from .assembly import (
    ASSEMBLY_FORMAT_VERSION,
    AssemblyBlock,
    AssemblyError,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
    TERMINATOR_OPCODES,
    parse_assembly,
)
from .ternary import (
    TernaryRangeError,
    TernaryWidth,
    TRYTE_MAX,
    add,
    compare,
    invert,
    tritwise_max,
    tritwise_min,
    validate,
)
from .assembly_verifier import AssemblyVerifier, AssemblyVerifierError, WIDTH_MAP
from .metrics import EmulationMetrics
from .numeric import (
    NumericError, NumericValue, checked_i64_add, checked_i64_sub, checked_i64_mul,
    checked_i64_div, checked_i64_neg, checked_i64_to_tryte,
    validate_f64, validate_i64,
)
try:
    from .dynamic import (
        DynamicBytes,
        DynamicCompositeVector,
        DynamicMap,
        DynamicSet,
        DynamicText,
        DynamicTextMap,
        DynamicVector,
    )
except ImportError:
    class _MissingDynamic:
        pass

    DynamicBytes = DynamicCompositeVector = DynamicMap = DynamicSet = (
        DynamicText
    ) = DynamicTextMap = DynamicVector = _MissingDynamic  # type: ignore[misc,assignment]
from .host_services import HostExecutionContext
from .ir import BITWISE_INTRINSIC_SIGNATURES, DYNAMIC_BUILTIN_SIGNATURES, IRType, composite_vector_runtime_signature
from .ir_emulator import (
    AggregateReferenceValue,
    ReferenceValue,
    SliceValue,
    _execute_dynamic_builtin,
    _ieee754_fma,
)


EmulatorError = AssemblyVerifierError


class NumericEmulatorError(EmulatorError, NumericError):
    """Structured EmulatorError that also preserves NumericError compatibility."""


AssemblyValue = (
    int
    | float
    | str
    | DynamicBytes
    | DynamicText
    | DynamicVector
    | DynamicCompositeVector
    | DynamicMap
    | DynamicTextMap
    | DynamicSet
    | ReferenceValue
    | SliceValue
    | AggregateReferenceValue
    | tuple[object, ...]
)

DEFAULT_MAX_MEMORY_TRITS = 6561
DEFAULT_MAX_FRAMES = 1024
DEFAULT_MAX_INSTRUCTIONS = 100_000


@dataclass(slots=True)
class Frame:
    function: AssemblyFunction
    registers: dict[int, AssemblyValue] = field(default_factory=dict)
    memory: dict[int, list[AssemblyValue | None]] = field(default_factory=dict)
    block_label: str = "entry"
    instruction_index: int = 0
    return_destinations: tuple[int, ...] = ()
    return_block: str | None = None
    return_instruction_index: int | None = None
    call_instruction: AssemblyInstruction | None = None
    register_types: dict[int, AssemblyType] = field(default_factory=dict)
    memory_definitions: dict[int, AssemblyMemoryObject] = field(default_factory=dict)
    memory_slice_cells: dict[int, tuple[_AssemblyReferenceCell, ...]] = field(default_factory=dict)


@dataclass(slots=True)
class _AssemblyReferenceCell:
    """A referenceable Assembly slot exposed through the IR runtime protocol."""

    read_value: Callable[[], AssemblyValue | None]
    write_value: Callable[[AssemblyValue], None]
    is_initialized: Callable[[], bool]

    @property
    def value(self) -> AssemblyValue:
        if not self.initialized:
            raise ValueError("read through an uninitialized Assembly reference")
        value = self.read_value()
        assert value is not None
        return value

    @value.setter
    def value(self, value: AssemblyValue) -> None:
        self.write_value(value)

    @property
    def initialized(self) -> bool:
        return self.is_initialized()


class Emulator(AssemblyVerifier):
    def __init__(
        self,
        *,
        max_frames: int = DEFAULT_MAX_FRAMES,
        max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
        max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS,
        enable_metrics: bool = False,
    ):
        if max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if max_instructions < 1:
            raise ValueError("max_instructions must be at least 1")
        if max_memory_trits < 1:
            raise ValueError("max_memory_trits must be at least 1")
        self.max_frames = max_frames
        self.max_instructions = max_instructions
        self.max_memory_trits = max_memory_trits
        super().__init__(max_memory_trits=max_memory_trits)
        self.metrics = EmulationMetrics() if enable_metrics else None

    def validate(
        self,
        program: AssemblyProgram,
        *,
        entry: str | None = None,
    ) -> None:
        """Validate assembly without executing it.

        Native backends use this public boundary so they only consume the same
        typed, structurally valid assembly accepted by the emulator.
        """

        super().validate(program, entry=entry)

    def execute(
        self,
        program: AssemblyProgram,
        entry: str = "main",
        *,
        capture_memory: list[dict[int, list[AssemblyValue | None]]] | None = None,
        host_context: HostExecutionContext | None = None,
    ) -> AssemblyValue:
        functions = self._validate_program(program)
        try:
            entry_function = functions[entry]
        except KeyError as error:
            raise EmulatorError(f"entry function '{entry}' was not found") from error
        if entry_function.parameters:
            raise EmulatorError(
                f"entry function '{entry}' must not declare parameters"
            )

        blocks = {
            function.name: {
                block.label: block for block in function.blocks
            }
            for function in program.functions
        }
        static_strings = {item.id: item.value for item in program.static_strings}
        host_context = HostExecutionContext() if host_context is None else host_context
        if not isinstance(host_context, HostExecutionContext):
            raise EmulatorError("host_context must be a HostExecutionContext")
        stack = [self._create_frame(entry_function)]
        executed = 0
        if self.metrics:
            # Phase 8: clear metrics for each run
            self.metrics.executed_s3_opcodes = 0
            self.metrics.maximum_frame_depth_observed = 1
            self.metrics.function_call_count = 0

        while stack:
            frame = stack[-1]
            block = blocks[frame.function.name][frame.block_label]
            if frame.instruction_index >= len(block.instructions):
                raise EmulatorError(
                    f"function '{frame.function.name}', block "
                    f"'{frame.block_label}' completed without a terminator"
                )
            if executed >= self.max_instructions:
                raise EmulatorError(
                    f"instruction limit {self.max_instructions} exceeded in "
                    f"function '{frame.function.name}'",
                    diagnostic_category=(
                        DiagnosticCategory.INSTRUCTION_LIMIT
                    ),
                    diagnostic_code=(
                        DiagnosticCode.RUNTIME_INSTRUCTION_LIMIT
                    ),
                    diagnostic_context={
                        "function": frame.function.name,
                        "block": frame.block_label,
                        "limit": self.max_instructions,
                    },
                )
            instruction = block.instructions[frame.instruction_index]
            executed += 1
            if self.metrics:
                self.metrics.executed_s3_opcodes = executed
            opcode = instruction.opcode

            try:
                if opcode is AssemblyOpcode.TCONST:
                    assert instruction.immediate is not None
                    self._write(
                        frame,
                        instruction.registers[0],
                        instruction.immediate,
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TCONST_STR:
                    assert instruction.static_string is not None
                    self._write(
                        frame,
                        instruction.registers[0],
                        instruction.static_string,
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TMOV:
                    self._write(
                        frame,
                        instruction.registers[0],
                        self._read(frame, instruction.registers[1], instruction),
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TINV:
                    source = instruction.registers[1]
                    type_name = self._register_type(frame, source, instruction)
                    value = self._read(frame, source, instruction)
                    if type_name is AssemblyType.I64:
                        result = checked_i64_neg(value)
                    elif type_name is AssemblyType.F64:
                        result = validate_f64(-float(value))
                    else:
                        result = invert(self._read_int(frame, source, instruction), WIDTH_MAP[type_name])
                    self._write(frame, instruction.registers[0], result, instruction)
                    frame.instruction_index += 1
                elif opcode in {
                    AssemblyOpcode.TADD,
                    AssemblyOpcode.TNDIFF,
                    AssemblyOpcode.TMUL,
                    AssemblyOpcode.TDIV,
                    AssemblyOpcode.TMIN,
                    AssemblyOpcode.TMAX,
                }:
                    destination, left_register, right_register = instruction.registers
                    type_name = self._register_type(
                        frame,
                        destination,
                        instruction,
                    )
                    left = self._read(frame, left_register, instruction)
                    right = self._read(frame, right_register, instruction)
                    if type_name is AssemblyType.I64:
                        if opcode is AssemblyOpcode.TADD:
                            result = checked_i64_add(left, right)
                        elif opcode is AssemblyOpcode.TNDIFF:
                            result = checked_i64_sub(left, right)
                        elif opcode is AssemblyOpcode.TMUL:
                            result = checked_i64_mul(left, right)
                        elif opcode is AssemblyOpcode.TDIV:
                            result = checked_i64_div(left, right)
                        else:
                            operation = tritwise_min if opcode is AssemblyOpcode.TMIN else tritwise_max
                            result = operation(left, right, WIDTH_MAP[type_name])
                    elif type_name is AssemblyType.F64:
                        if opcode is AssemblyOpcode.TADD:
                            result = validate_f64(float(left) + float(right))
                        elif opcode is AssemblyOpcode.TNDIFF:
                            result = validate_f64(float(left) - float(right))
                        elif opcode is AssemblyOpcode.TMUL:
                            result = validate_f64(float(left) * float(right))
                        elif opcode is AssemblyOpcode.TDIV:
                            result = NumericValue.f64(float(left)).divide(NumericValue.f64(float(right))).value
                        else:
                            raise EmulatorError("balanced-ternary extreme operation received f64")
                    else:
                        operation = {
                            AssemblyOpcode.TADD: add,
                            AssemblyOpcode.TMIN: tritwise_min,
                            AssemblyOpcode.TMAX: tritwise_max,
                        }[opcode]
                        result = operation(left, right, WIDTH_MAP[type_name])
                    self._write(frame, destination, result, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TREL:
                    destination, left_register, right_register = instruction.registers
                    left = self._read(frame, left_register, instruction)
                    right = self._read(frame, right_register, instruction)
                    truth = {
                        0: left == right,
                        1: left != right,
                        2: left < right,
                        3: left <= right,
                        4: left > right,
                        5: left >= right,
                    }[instruction.immediate]
                    self._write(frame, destination, -1 if truth else 0, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TCVT:
                    destination, source = instruction.registers
                    source_type = self._register_type(frame, source, instruction)
                    destination_type = self._register_type(frame, destination, instruction)
                    value = self._read(frame, source, instruction)
                    if destination_type is AssemblyType.I64:
                        result = validate_i64(int(value))
                    elif destination_type is AssemblyType.F64:
                        result = validate_f64(value)
                    elif source_type is AssemblyType.I64 and destination_type is AssemblyType.TRYTE:
                        result = checked_i64_to_tryte(value)
                    else:
                        raise EmulatorError(f"unsupported explicit conversion {source_type.value} -> {destination_type.value}")
                    self._write(frame, destination, result, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TCMP:
                    destination, left_register, right_register = instruction.registers
                    source_type = self._register_type(
                        frame,
                        left_register,
                        instruction,
                    )
                    left = self._read(frame, left_register, instruction)
                    right = self._read(frame, right_register, instruction)
                    if source_type in {AssemblyType.I64, AssemblyType.F64}:
                        result = -1 if left < right else 1 if left > right else 0
                    else:
                        result = compare(left, right, WIDTH_MAP[source_type])
                    self._write(frame, destination, result, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TSTORE:
                    index_register, source_register = instruction.registers
                    index = self._read_int(frame, index_register, instruction)
                    value = self._read(frame, source_register, instruction)
                    self._store_memory(
                        frame,
                        instruction,
                        index,
                        value,
                        source_register,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TLOAD:
                    destination, index_register = instruction.registers
                    index = self._read_int(frame, index_register, instruction)
                    value = self._load_memory(frame, instruction, index)
                    self._write(frame, destination, value, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TADDR:
                    self._execute_address(frame, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TAGGADDR:
                    if not instruction.reference_aggregate:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "aggregate reference is missing its type identity",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    destination = instruction.registers[0]
                    field_registers = instruction.registers[1:]
                    if len(field_registers) != len(instruction.aggregate_field_paths):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "aggregate reference field layout is inconsistent",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    fields = tuple(
                        (
                            path,
                            self._register_reference_cell(frame, field_reg, instruction),
                        )
                        for path, field_reg in zip(
                            instruction.aggregate_field_paths,
                            field_registers,
                            strict=True,
                        )
                    )
                    self._write(
                        frame,
                        destination,
                        AggregateReferenceValue(
                            instruction.reference_aggregate,
                            fields,
                            instruction.reference_mutable,
                        ),
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TAGGLOAD:
                    destination, reference_register = instruction.registers
                    aggregate = self._read(frame, reference_register, instruction)
                    if not isinstance(aggregate, AggregateReferenceValue):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"register r{reference_register} does not contain an aggregate reference",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    cell = aggregate.field(instruction.aggregate_field_path)
                    if not cell.initialized:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "uninitialized aggregate field load",
                            DiagnosticCategory.UNINITIALIZED,
                            DiagnosticCode.RUNTIME_UNINITIALIZED_REGISTER,
                        )
                    self._write(frame, destination, cell.value, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TAGGFIELDADDR:
                    destination, reference_register = instruction.registers
                    aggregate = self._read(frame, reference_register, instruction)
                    if not isinstance(aggregate, AggregateReferenceValue):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"register r{reference_register} does not contain an aggregate reference",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    cell = aggregate.field(instruction.aggregate_field_path)
                    self._write(
                        frame,
                        destination,
                        ReferenceValue(cell, 0, instruction.reference_mutable),
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TSLEN:
                    destination = instruction.registers[0]
                    slice_val = self._read(frame, instruction.registers[1], instruction)
                    if not isinstance(slice_val, SliceValue):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "invalid slice value",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    self._write(frame, destination, slice_val.length, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TSLOAD:
                    destination, ref_reg, _len_reg, idx_reg = instruction.registers
                    slice_val = self._read(frame, ref_reg, instruction)
                    index = self._read_int(frame, idx_reg, instruction)
                    if not isinstance(slice_val, SliceValue) or not (0 <= index < slice_val.length):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"[bounds] slice index {index} is outside [0, {slice_val.length if isinstance(slice_val, SliceValue) else 0})",
                            DiagnosticCategory.BOUNDS,
                            DiagnosticCode.RUNTIME_BOUNDS,
                            index=index,
                        )
                    cell = slice_val.cells[slice_val.offset + index]
                    if not cell.initialized:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"uninitialized slice load at index {index}",
                            DiagnosticCategory.UNINITIALIZED,
                            DiagnosticCode.RUNTIME_UNINITIALIZED_MEMORY,
                            index=index,
                        )
                    self._write(frame, destination, cell.value, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TSSTORE:
                    ref_reg, _len_reg, idx_reg, src_reg = instruction.registers
                    slice_val = self._read(frame, ref_reg, instruction)
                    index = self._read_int(frame, idx_reg, instruction)
                    if not isinstance(slice_val, SliceValue) or not slice_val.mutable:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "immutable slice store",
                            DiagnosticCategory.IMMUTABLE_WRITE,
                            DiagnosticCode.RUNTIME_IMMUTABLE_WRITE,
                        )
                    if not (0 <= index < slice_val.length):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"[bounds] slice index {index} is outside [0, {slice_val.length})",
                            DiagnosticCategory.BOUNDS,
                            DiagnosticCode.RUNTIME_BOUNDS,
                            index=index,
                        )
                    slice_val.cells[slice_val.offset + index].value = self._read(
                        frame, src_reg, instruction
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TSLICE_NO_ALIAS:
                    destination, left_reg, left_len_reg, right_reg, right_len_reg = instruction.registers
                    left = self._read(frame, left_reg, instruction)
                    left_len = self._read_int(frame, left_len_reg, instruction)
                    right = self._read(frame, right_reg, instruction)
                    right_len = self._read_int(frame, right_len_reg, instruction)
                    if not isinstance(left, SliceValue) or not isinstance(right, SliceValue):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "TSLICE_NO_ALIAS requires slice values",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    if left.cells is not right.cells or left_len <= 0 or right_len <= 0:
                        self._write(frame, destination, -1, instruction)
                    else:
                        disjoint = (left.offset + left_len <= right.offset) or (right.offset + right_len <= left.offset)
                        self._write(frame, destination, -1 if disjoint else 0, instruction)
                    frame.instruction_index += 1
                elif opcode in {
                    AssemblyOpcode.TVEC_CPU_HAS_SSE2,
                    AssemblyOpcode.TVEC_CPU_HAS_AVX2,
                    AssemblyOpcode.TVEC_CPU_HAS_FMA,
                }:
                    self._write(frame, instruction.registers[0], -1, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TVEC_ZEROUPPER:
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_LOAD_F64X2, AssemblyOpcode.TVEC_LOAD_F64X4}:
                    lanes = 2 if opcode is AssemblyOpcode.TVEC_LOAD_F64X2 else 4
                    destination, ref_reg, _len_reg, idx_reg = instruction.registers
                    slice_val = self._read(frame, ref_reg, instruction)
                    index = self._read_int(frame, idx_reg, instruction)
                    if not isinstance(slice_val, SliceValue) or index < 0 or index + lanes - 1 >= slice_val.length:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"[bounds] {opcode.value} index {index} is out of bounds",
                            DiagnosticCategory.BOUNDS,
                            DiagnosticCode.RUNTIME_BOUNDS,
                            index=index,
                        )
                    cells = [slice_val.cells[slice_val.offset + index + k] for k in range(lanes)]
                    if any(not c.initialized for c in cells):
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"uninitialized {opcode.value}",
                            DiagnosticCategory.UNINITIALIZED,
                            DiagnosticCode.RUNTIME_UNINITIALIZED_MEMORY,
                        )
                    self._write(frame, destination, tuple(float(c.value) for c in cells), instruction)
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_STORE_F64X2, AssemblyOpcode.TVEC_STORE_F64X4}:
                    lanes = 2 if opcode is AssemblyOpcode.TVEC_STORE_F64X2 else 4
                    ref_reg, _len_reg, idx_reg, vec_reg = instruction.registers
                    slice_val = self._read(frame, ref_reg, instruction)
                    index = self._read_int(frame, idx_reg, instruction)
                    vec = self._read(frame, vec_reg, instruction)
                    if not isinstance(slice_val, SliceValue) or not slice_val.mutable:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"immutable {opcode.value}",
                            DiagnosticCategory.IMMUTABLE_WRITE,
                            DiagnosticCode.RUNTIME_IMMUTABLE_WRITE,
                        )
                    if index < 0 or index + lanes - 1 >= slice_val.length:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"[bounds] {opcode.value} index {index} is out of bounds",
                            DiagnosticCategory.BOUNDS,
                            DiagnosticCode.RUNTIME_BOUNDS,
                            index=index,
                        )
                    for k in range(lanes):
                        slice_val.cells[slice_val.offset + index + k].value = float(vec[k])  # type: ignore[index]
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_SPLAT_F64X2, AssemblyOpcode.TVEC_SPLAT_F64X4}:
                    lanes = 2 if opcode is AssemblyOpcode.TVEC_SPLAT_F64X2 else 4
                    scalar = float(self._read(frame, instruction.registers[1], instruction))  # type: ignore[arg-type]
                    self._write(frame, instruction.registers[0], (scalar,) * lanes, instruction)
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_ADD_F64X2, AssemblyOpcode.TVEC_ADD_F64X4}:
                    a = self._read(frame, instruction.registers[1], instruction)
                    b = self._read(frame, instruction.registers[2], instruction)
                    self._write(frame, instruction.registers[0], tuple(x + y for x, y in zip(a, b)), instruction)  # type: ignore[arg-type]
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_SUB_F64X2, AssemblyOpcode.TVEC_SUB_F64X4}:
                    a = self._read(frame, instruction.registers[1], instruction)
                    b = self._read(frame, instruction.registers[2], instruction)
                    self._write(frame, instruction.registers[0], tuple(x - y for x, y in zip(a, b)), instruction)  # type: ignore[arg-type]
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_MUL_F64X2, AssemblyOpcode.TVEC_MUL_F64X4}:
                    a = self._read(frame, instruction.registers[1], instruction)
                    b = self._read(frame, instruction.registers[2], instruction)
                    self._write(frame, instruction.registers[0], tuple(x * y for x, y in zip(a, b)), instruction)  # type: ignore[arg-type]
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_DIV_F64X2, AssemblyOpcode.TVEC_DIV_F64X4}:
                    a = self._read(frame, instruction.registers[1], instruction)
                    b = self._read(frame, instruction.registers[2], instruction)
                    try:
                        result_vec = tuple(
                            NumericValue.f64(float(x)).divide(NumericValue.f64(float(y))).value
                            for x, y in zip(a, b)  # type: ignore[arg-type]
                        )
                    except ZeroDivisionError as error:
                        raise NumericError("division by zero") from error
                    self._write(frame, instruction.registers[0], result_vec, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TVEC_FMA_F64X4:
                    a = self._read(frame, instruction.registers[1], instruction)
                    b = self._read(frame, instruction.registers[2], instruction)
                    c = self._read(frame, instruction.registers[3], instruction)
                    self._write(
                        frame,
                        instruction.registers[0],
                        tuple(_ieee754_fma(a[k], b[k], c[k]) for k in range(4)),  # type: ignore[index]
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TVEC_REDUCE_ADD_F64X2:
                    vec = self._read(frame, instruction.registers[1], instruction)
                    self._write(frame, instruction.registers[0], vec[0] + vec[1], instruction)  # type: ignore[index]
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TVEC_REDUCE_ADD_F64X4:
                    vec = self._read(frame, instruction.registers[1], instruction)
                    self._write(
                        frame,
                        instruction.registers[0],
                        (vec[0] + vec[2]) + (vec[1] + vec[3]),  # type: ignore[index]
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode in {AssemblyOpcode.TVEC_ORDERED_ADD_F64X2, AssemblyOpcode.TVEC_ORDERED_ADD_F64X4}:
                    acc = float(self._read(frame, instruction.registers[1], instruction))  # type: ignore[arg-type]
                    vec = self._read(frame, instruction.registers[2], instruction)
                    for v in vec:  # type: ignore[union-attr]
                        acc = acc + v
                    self._write(frame, instruction.registers[0], acc, instruction)
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TREFLOAD:
                    destination, reference_register = instruction.registers
                    reference = self._read_reference(
                        frame, reference_register, instruction
                    )
                    self._write(
                        frame,
                        destination,
                        reference.cell.value,
                        instruction,
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TREFSTORE:
                    reference_register, source_register = instruction.registers
                    reference = self._read_reference(
                        frame, reference_register, instruction
                    )
                    if not reference.mutable:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            "shared reference store",
                            DiagnosticCategory.IMMUTABLE_WRITE,
                            DiagnosticCode.RUNTIME_IMMUTABLE_WRITE,
                        )
                    reference.cell.value = self._read(
                        frame, source_register, instruction
                    )
                    frame.instruction_index += 1
                elif opcode is AssemblyOpcode.TJMP:
                    frame.block_label = instruction.labels[0]
                    frame.instruction_index = 0
                elif opcode is AssemblyOpcode.TBR3:
                    condition = self._read_int(
                        frame,
                        instruction.registers[0],
                        instruction,
                    )
                    target_index = {-1: 0, 0: 1, 1: 2}[condition]
                    frame.block_label = instruction.labels[target_index]
                    frame.instruction_index = 0
                elif opcode is AssemblyOpcode.TCALL:
                    assert instruction.callee is not None
                    argument_values = [
                        self._read(frame, register, instruction)
                        for register in instruction.argument_registers
                    ]
                    signature = DYNAMIC_BUILTIN_SIGNATURES.get(instruction.callee)
                    if signature is None:
                        signature = BITWISE_INTRINSIC_SIGNATURES.get(instruction.callee)
                    if signature is None:
                        signature = composite_vector_runtime_signature(
                            instruction.callee
                        )
                    if signature is not None:
                        argument_types, result_types = signature
                        if len(argument_values) != len(argument_types):
                            raise self._runtime_error(
                                frame,
                                instruction,
                                f"dynamic builtin '{instruction.callee}' argument width mismatch",
                                DiagnosticCategory.INTERNAL,
                                DiagnosticCode.RUNTIME_INVALID_STATE,
                            )
                        for register, expected, value in zip(
                            instruction.argument_registers,
                            argument_types,
                            argument_values,
                            strict=True,
                        ):
                            if expected is IRType.REFERENCE and not isinstance(
                                value, ReferenceValue
                            ):
                                raise self._runtime_error(
                                    frame,
                                    instruction,
                                    f"dynamic builtin '{instruction.callee}' requires a reference argument",
                                    DiagnosticCategory.INTERNAL,
                                    DiagnosticCode.RUNTIME_INVALID_STATE,
                                    notes=(f"register r{register}",),
                                )
                        runtime_arguments = tuple(
                            static_strings.get(value, value)
                            if expected is IRType.STRING and isinstance(value, str)
                            else value
                            for expected, value in zip(
                                argument_types, argument_values, strict=True
                            )
                        )
                        result = _execute_dynamic_builtin(
                            instruction.callee,
                            runtime_arguments,
                            runtime=host_context.resources,
                        )
                        values = (
                            result
                            if isinstance(result, tuple)
                            and len(instruction.result_registers) > 1
                            else (result,)
                        )
                        if len(values) != len(instruction.result_registers):
                            raise self._runtime_error(
                                frame,
                                instruction,
                                f"dynamic builtin '{instruction.callee}' result width mismatch",
                                DiagnosticCategory.INTERNAL,
                                DiagnosticCode.RUNTIME_INVALID_STATE,
                            )
                        for destination, value in zip(
                            instruction.result_registers, values, strict=True
                        ):
                            self._write(frame, destination, value, instruction)
                        frame.instruction_index += 1
                        continue

                    if len(stack) >= self.max_frames:
                        raise self._runtime_error(
                            frame,
                            instruction,
                            f"frame limit {self.max_frames} exceeded",
                            DiagnosticCategory.FRAME_LIMIT,
                            DiagnosticCode.RUNTIME_FRAME_LIMIT,
                            limit=self.max_frames,
                        )
                    callee = functions[instruction.callee]
                    return_block = frame.block_label
                    frame.instruction_index += 1
                    return_index = frame.instruction_index
                    callee_registers = {
                        parameter.register: value
                        for parameter, value in zip(
                            callee.parameters,
                            argument_values,
                            strict=True,
                        )
                    }
                    stack.append(
                        self._create_frame(
                            callee,
                            registers=callee_registers,
                            return_destinations=instruction.result_registers,
                            return_block=return_block,
                            return_instruction_index=return_index,
                            call_instruction=instruction,
                        )
                    )
                    if self.metrics:
                        self.metrics.function_call_count += 1
                        if len(stack) > self.metrics.maximum_frame_depth_observed:
                            self.metrics.maximum_frame_depth_observed = len(stack)
                elif opcode is AssemblyOpcode.TRET:
                    result = tuple(
                        self._read(frame, register, instruction)
                        for register in instruction.registers
                    )
                    completed = stack.pop()
                    if not stack:
                        if capture_memory is not None:
                            capture_memory.append(completed.memory)
                        return result if len(result) > 1 else result[0]
                    caller = stack[-1]
                    assert completed.call_instruction is not None
                    if (
                        caller.block_label != completed.return_block
                        or caller.instruction_index
                        != completed.return_instruction_index
                    ):
                        raise self._runtime_error(
                            caller,
                            completed.call_instruction,
                            f"corrupt return position after calling "
                            f"'{completed.function.name}'",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    if completed.return_destinations and (
                        len(completed.return_destinations) != len(result)
                    ):
                        raise self._runtime_error(
                            caller,
                            completed.call_instruction,
                            "call result width mismatch",
                            DiagnosticCategory.INTERNAL,
                            DiagnosticCode.RUNTIME_INVALID_STATE,
                        )
                    if completed.return_destinations:
                        for destination, value in zip(
                            completed.return_destinations,
                            result,
                            strict=True,
                        ):
                            self._write(
                                caller,
                                destination,
                                value,
                                completed.call_instruction,
                            )
                else:
                    raise self._runtime_error(
                        frame,
                        instruction,
                        f"unsupported opcode {opcode.value}",
                        DiagnosticCategory.INTERNAL,
                        DiagnosticCode.RUNTIME_INVALID_STATE,
                    )
            except TernaryRangeError as error:
                raise self._runtime_error(
                    frame,
                    instruction,
                    str(error),
                    DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                    value=error.value,
                    lower_bound=error.lower_bound,
                    upper_bound=error.upper_bound,
                ) from error
            except NumericError as error:
                base = self._runtime_error(
                    frame,
                    instruction,
                    str(error),
                    DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                )
                raise NumericEmulatorError(
                    str(base),
                    diagnostic_message=base.diagnostic_message,
                    diagnostic_category=base.diagnostic_category,
                    diagnostic_code=base.diagnostic_code,
                    diagnostic_context=base.diagnostic_context,
                    location=base.location,
                ) from error

        raise EmulatorError(
            "execution stopped without returning a value",
            diagnostic_category=DiagnosticCategory.INTERNAL,
            diagnostic_code=DiagnosticCode.RUNTIME_INVALID_STATE,
        )

    def _register_reference_cell(
        self, frame: Frame, source: int, instruction: AssemblyInstruction
    ) -> _AssemblyReferenceCell:
        return _AssemblyReferenceCell(
            read_value=lambda: frame.registers.get(source),
            write_value=lambda value: self._write(frame, source, value, instruction),
            is_initialized=lambda: source in frame.registers,
        )

    def _memory_slice_cells(
        self,
        frame: Frame,
        memory: AssemblyMemoryObject,
        instruction: AssemblyInstruction,
    ) -> tuple[_AssemblyReferenceCell, ...]:
        existing = frame.memory_slice_cells.get(memory.index)
        if existing is not None:
            return existing
        cells = frame.memory[memory.index]
        wrapped = tuple(
            _AssemblyReferenceCell(
                read_value=lambda i=idx: cells[i],
                write_value=lambda value, i=idx: self._write_memory_reference(
                    frame, memory, i, value, instruction
                ),
                is_initialized=lambda i=idx: cells[i] is not None,
            )
            for idx in range(memory.length)
        )
        frame.memory_slice_cells[memory.index] = wrapped
        return wrapped

    def _execute_address(
        self, frame: Frame, instruction: AssemblyInstruction
    ) -> None:
        destination = instruction.registers[0]
        if instruction.reference_is_slice:
            if instruction.memory is None:
                raise self._runtime_error(
                    frame,
                    instruction,
                    "slice address requires a backing memory object",
                    DiagnosticCategory.INTERNAL,
                    DiagnosticCode.RUNTIME_INVALID_STATE,
                )
            memory = self._memory_definition(frame, instruction.memory, instruction)
            wrapped_cells = self._memory_slice_cells(frame, memory, instruction)
            self._write(
                frame,
                destination,
                SliceValue(
                    wrapped_cells,
                    0,
                    memory.length,
                    instruction.reference_mutable,
                ),
                instruction,
            )
            return
        if instruction.memory is None:
            source = instruction.registers[1]
            cell = self._register_reference_cell(frame, source, instruction)
        else:
            memory = self._memory_definition(frame, instruction.memory, instruction)
            index = (
                self._read_int(frame, instruction.registers[1], instruction)
                if len(instruction.registers) > 1
                else 0
            )
            index = self._checked_memory_index(frame, instruction, memory, index)
            cells = frame.memory[memory.index]
            cell = _AssemblyReferenceCell(
                read_value=lambda: cells[index],
                write_value=lambda value: self._write_memory_reference(
                    frame, memory, index, value, instruction
                ),
                is_initialized=lambda: cells[index] is not None,
            )
        self._write(
            frame,
            destination,
            ReferenceValue(cell, 0, instruction.reference_mutable),
            instruction,
        )

    def _write_memory_reference(
        self,
        frame: Frame,
        memory: AssemblyMemoryObject,
        index: int,
        value: AssemblyValue,
        instruction: AssemblyInstruction,
    ) -> None:
        cells = frame.memory[memory.index]
        if not memory.mutable and cells[index] is not None:
            raise self._runtime_error(
                frame,
                instruction,
                f"memory m{memory.index} index {index} is immutable and already initialized",
                DiagnosticCategory.IMMUTABLE_WRITE,
                DiagnosticCode.RUNTIME_IMMUTABLE_WRITE,
                memory=f"m{memory.index}",
                index=index,
            )
        self._validate_value(
            frame, memory.element_type, value, instruction, register=None
        )
        cells[index] = value

    def _read_reference(
        self, frame: Frame, register: int, instruction: AssemblyInstruction
    ) -> ReferenceValue:
        value = self._read(frame, register, instruction)
        if not isinstance(value, ReferenceValue):
            raise self._runtime_error(
                frame,
                instruction,
                f"register r{register} does not contain a reference",
                DiagnosticCategory.INTERNAL,
                DiagnosticCode.RUNTIME_INVALID_STATE,
                notes=(f"register r{register}",),
            )
        return value

    def _create_frame(
        self,
        function: AssemblyFunction,
        *,
        registers: dict[int, int] | None = None,
        return_destinations: tuple[int, ...] = (),
        return_block: str | None = None,
        return_instruction_index: int | None = None,
        call_instruction: AssemblyInstruction | None = None,
    ) -> Frame:
        self._validate_memory_budget(function)
        return Frame(
            function,
            registers={} if registers is None else dict(registers),
            memory={
                memory.index: [None] * memory.length
                for memory in function.memory_objects
            },
            return_destinations=return_destinations,
            return_block=return_block,
            return_instruction_index=return_instruction_index,
            call_instruction=call_instruction,
            register_types=function.all_register_types,
            memory_definitions={
                memory.index: memory for memory in function.memory_objects
            },
        )

    def _validate_memory_budget(self, function: AssemblyFunction) -> None:
        memory_cost = sum(
            memory.length
            * (1 if memory.element_type is AssemblyType.TRIT else 6)
            for memory in function.memory_objects
        )
        if memory_cost > self.max_memory_trits:
            raise EmulatorError(
                f"function '{function.name}' requires {memory_cost} logical "
                f"trits of frame memory; limit is {self.max_memory_trits}"
            )

    @staticmethod
    def _memory_definition(
        frame: Frame,
        memory_index: int | None,
        instruction: AssemblyInstruction,
    ) -> AssemblyMemoryObject:
        if memory_index is not None:
            cached = frame.memory_definitions.get(memory_index)
            if cached is not None:
                return cached
        for memory in frame.function.memory_objects:
            if memory.index == memory_index:
                return memory
        raise EmulatorError(
            Emulator._context(
                frame,
                instruction,
                f"unknown memory object m{memory_index}",
            )
        )

    @classmethod
    def _checked_memory_index(
        cls,
        frame: Frame,
        instruction: AssemblyInstruction,
        memory: AssemblyMemoryObject,
        index: int,
    ) -> int:
        if index < 0 or index >= memory.length:
            raise cls._runtime_error(
                frame,
                instruction,
                f"[bounds] memory m{memory.index} index {index} is outside "
                f"[0, {memory.length})",
                DiagnosticCategory.BOUNDS,
                DiagnosticCode.RUNTIME_BOUNDS,
                memory=f"m{memory.index}",
                index=index,
                lower_bound=0,
                upper_bound=memory.length,
            )
        return index

    def _store_memory(
        self,
        frame: Frame,
        instruction: AssemblyInstruction,
        index: int,
        value: AssemblyValue,
        source_register: int,
    ) -> None:
        memory = self._memory_definition(frame, instruction.memory, instruction)
        index = self._checked_memory_index(frame, instruction, memory, index)
        source_type = self._register_type(frame, source_register, instruction)
        if source_type is not memory.element_type:
            raise EmulatorError(
                self._context(
                    frame,
                    instruction,
                    f"memory m{memory.index} expects {memory.element_type.value}, "
                    f"got {source_type.value}",
                )
            )
        self._validate_value(
            frame,
            memory.element_type,
            value,
            instruction,
            register=source_register,
            memory_index=index,
            memory_name=f"m{memory.index}",
        )
        cells = frame.memory[memory.index]
        if not memory.mutable and cells[index] is not None:
            raise self._runtime_error(
                frame,
                instruction,
                f"memory m{memory.index} index {index} is immutable and "
                "already initialized",
                DiagnosticCategory.IMMUTABLE_WRITE,
                DiagnosticCode.RUNTIME_IMMUTABLE_WRITE,
                memory=f"m{memory.index}",
                index=index,
            )
        cells[index] = value

    def _load_memory(
        self,
        frame: Frame,
        instruction: AssemblyInstruction,
        index: int,
    ) -> AssemblyValue:
        memory = self._memory_definition(frame, instruction.memory, instruction)
        index = self._checked_memory_index(frame, instruction, memory, index)
        value = frame.memory[memory.index][index]
        if value is None:
            raise self._runtime_error(
                frame,
                instruction,
                f"uninitialized memory m{memory.index} at index {index} "
                f"(length {memory.length})",
                DiagnosticCategory.UNINITIALIZED,
                DiagnosticCode.RUNTIME_UNINITIALIZED_MEMORY,
                memory=f"m{memory.index}",
                index=index,
                limit=memory.length,
            )
        return value

    def _register_type(
        self,
        frame: Frame,
        register: int,
        instruction: AssemblyInstruction,
    ) -> AssemblyType:
        type_name = frame.register_types.get(register)
        if type_name is None:
            type_name = frame.function.type_of(register)
        if type_name is None:
            raise EmulatorError(
                self._context(frame, instruction, f"invalid register r{register}")
            )
        return type_name

    def _read(
        self,
        frame: Frame,
        register: int,
        instruction: AssemblyInstruction,
    ) -> AssemblyValue:
        self._register_type(frame, register, instruction)
        try:
            return frame.registers[register]
        except KeyError as error:
            raise self._runtime_error(
                frame,
                instruction,
                f"uninitialized register r{register}",
                DiagnosticCategory.UNINITIALIZED,
                DiagnosticCode.RUNTIME_UNINITIALIZED_REGISTER,
                notes=(f"register r{register}",),
            ) from error

    def _read_int(
        self,
        frame: Frame,
        register: int,
        instruction: AssemblyInstruction,
    ) -> int:
        value = self._read(frame, register, instruction)
        if not isinstance(value, int):
            raise self._runtime_error(
                frame,
                instruction,
                f"register r{register} does not contain a numeric value",
                DiagnosticCategory.INTERNAL,
                DiagnosticCode.RUNTIME_INVALID_STATE,
                notes=(f"register r{register}",),
            )
        return value

    def _write(
        self,
        frame: Frame,
        register: int,
        value: AssemblyValue,
        instruction: AssemblyInstruction,
    ) -> None:
        type_name = self._register_type(frame, register, instruction)
        self._validate_value(
            frame, type_name, value, instruction, register=register
        )
        frame.registers[register] = value

    @classmethod
    def _validate_value(
        cls,
        frame: Frame,
        type_name: AssemblyType,
        value: AssemblyValue,
        instruction: AssemblyInstruction,
        *,
        register: int | None,
        memory_index: int | None = None,
        memory_name: str | None = None,
    ) -> None:
        subject = (
            f"register r{register}"
            if register is not None
            else f"memory {memory_name} index {memory_index}"
        )
        notes = () if register is None else (f"register r{register}",)
        if type_name is AssemblyType.STRING:
            if not isinstance(value, str):
                raise cls._runtime_error(frame, instruction, f"{subject} expects a string handle", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
        elif type_name is AssemblyType.BYTES:
            if not isinstance(value, DynamicBytes):
                raise cls._runtime_error(frame, instruction, f"{subject} expects a bytes value", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
        elif type_name is AssemblyType.TEXT:
            if not isinstance(value, DynamicText):
                raise cls._runtime_error(frame, instruction, f"{subject} expects a text value", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
        elif type_name is AssemblyType.VECTOR:
            if not isinstance(value, (DynamicVector, DynamicCompositeVector, DynamicMap, DynamicTextMap, DynamicSet)):
                raise cls._runtime_error(frame, instruction, f"{subject} expects a dynamic collection value", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
        elif type_name is AssemblyType.REFERENCE:
            if not isinstance(value, (ReferenceValue, SliceValue, AggregateReferenceValue)):
                raise cls._runtime_error(frame, instruction, f"{subject} expects a reference", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
        elif type_name in {AssemblyType.F64X2, AssemblyType.F64X4}:
            expected_len = 2 if type_name is AssemblyType.F64X2 else 4
            if not isinstance(value, tuple) or len(value) != expected_len:
                raise cls._runtime_error(frame, instruction, f"{subject} expects a {type_name.value} value", DiagnosticCategory.INTERNAL, DiagnosticCode.RUNTIME_INVALID_STATE, notes=notes)
            try:
                for lane in value:
                    validate_f64(lane)
            except (NumericError, TypeError, ValueError) as error:
                raise cls._runtime_error(
                    frame, instruction, str(error), DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                    notes=notes,
                ) from error
        elif type_name is AssemblyType.I64:
            try:
                validate_i64(value)
            except (NumericError, TypeError, ValueError) as error:
                raise cls._runtime_error(
                    frame, instruction, str(error), DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                    notes=notes,
                ) from error
        elif type_name is AssemblyType.F64:
            try:
                validate_f64(value)
            except (NumericError, TypeError, ValueError) as error:
                raise cls._runtime_error(
                    frame, instruction, str(error), DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                    notes=notes,
                ) from error
        else:
            if not isinstance(value, int):
                raise cls._runtime_error(
                    frame,
                    instruction,
                    f"{subject} expects a numeric value",
                    DiagnosticCategory.INTERNAL,
                    DiagnosticCode.RUNTIME_INVALID_STATE,
                    notes=notes,
                )
            try:
                validate(value, WIDTH_MAP[type_name])
            except TernaryRangeError as error:
                raise cls._runtime_error(
                    frame,
                    instruction,
                    str(error),
                    DiagnosticCategory.OVERFLOW,
                    DiagnosticCode.RUNTIME_OVERFLOW,
                    notes=notes,
                    value=error.value,
                    lower_bound=error.lower_bound,
                    upper_bound=error.upper_bound,
                ) from error

    @classmethod
    def _runtime_error(
        cls,
        frame: Frame,
        instruction: AssemblyInstruction,
        message: str,
        category: DiagnosticCategory,
        code: DiagnosticCode,
        **context: object,
    ) -> EmulatorError:
        notes: tuple[str, ...] = ()
        if instruction.line is not None:
            notes = (f"assembly line {instruction.line}",)
        supplied_notes = context.pop("notes", ())
        if isinstance(supplied_notes, str):
            supplied_notes = (supplied_notes,)
        return EmulatorError(
            cls._context(frame, instruction, message),
            diagnostic_message=message,
            diagnostic_category=category,
            diagnostic_code=code,
            diagnostic_context={
                "function": frame.function.name,
                "block": frame.block_label,
                "opcode": instruction.opcode.value,
                "notes": (*notes, *supplied_notes),
                **context,
            },
            location=instruction.source,
        )

    @staticmethod
    def _static_context(
        function: AssemblyFunction,
        block: AssemblyBlock,
        instruction: AssemblyInstruction,
        message: str,
    ) -> str:
        pieces = [
            f"function '{function.name}'",
            f"block '{block.label}'",
            instruction.opcode.value,
        ]
        if instruction.line is not None:
            pieces.append(f"assembly line {instruction.line}")
        if instruction.source is not None:
            pieces.append(
                f"source {instruction.source.line}:{instruction.source.column}"
            )
        return f"{', '.join(pieces)}: {message}"

    @classmethod
    def _context(
        cls,
        frame: Frame,
        instruction: AssemblyInstruction,
        message: str,
    ) -> str:
        block = AssemblyBlock(frame.block_label, ())
        return cls._static_context(
            frame.function,
            block,
            instruction,
            message,
        )


def execute_assembly(
    assembly: str | AssemblyProgram,
    entry: str = "main",
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_memory_trits: int = DEFAULT_MAX_MEMORY_TRITS,
) -> AssemblyValue:
    program = parse_assembly(assembly) if isinstance(assembly, str) else assembly
    from .backends._hosted_execution import _execute_hosted_assembly

    return _execute_hosted_assembly(
        program,
        entry,
        max_frames=max_frames,
        max_instructions=max_instructions,
        max_memory_trits=max_memory_trits,
    )
