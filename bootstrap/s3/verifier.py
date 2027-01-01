"""Structural, type, memory, CFG, and dominance verifier for S3 IR."""

from __future__ import annotations

from .diagnostics import (
    DiagnosticCategory,
    DiagnosticCode,
    DiagnosticPhase,
    S3Error,
    SourceLocation,
)
from .ir import (
    BITWISE_INTRINSIC_SIGNATURES,
    DYNAMIC_BUILTIN_SIGNATURES,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IRModule,
    IROpcode,
    IRRegister,
    IRType,
    TERMINATOR_OPCODES,
    composite_vector_runtime_signature,
)
from .ternary import TRYTE_MAX, TernaryRangeError, TernaryWidth, validate
from .numeric import NumericError, validate_f64, validate_i64


class IRVerificationError(S3Error):
    category = "IR verification error"
    diagnostic_category = DiagnosticCategory.VERIFICATION
    diagnostic_code = DiagnosticCode.VERIFY_INVALID_IR
    diagnostic_phase = DiagnosticPhase.VERIFICATION


WIDTH_MAP = {
    IRType.TRIT: TernaryWidth.TRIT,
    IRType.TRYTE: TernaryWidth.TRYTE,
}

Definition = tuple[str, int] | None  # None denotes a parameter.

_DYNAMIC_IR_TYPES = frozenset({IRType.BYTES, IRType.TEXT, IRType.VECTOR})
_ADDRESS_TARGET_TYPES = frozenset({
    IRType.TRIT,
    IRType.TRYTE,
    IRType.I64,
    IRType.F64,
    IRType.STRING,
    IRType.BYTES,
    IRType.TEXT,
    IRType.VECTOR,
})
_NUMERIC_RELATE_TYPES = frozenset({IRType.TRIT, IRType.TRYTE, IRType.I64, IRType.F64})
_BINARY_ARITH_OPCODES = frozenset({
    IROpcode.ADD,
    IROpcode.NUMERIC_DIFFERENCE,
    IROpcode.MULTIPLY,
    IROpcode.DIVIDE,
    IROpcode.MINIMUM,
    IROpcode.MAXIMUM,
})
_MUL_DIV_DIFF_OPCODES = frozenset({
    IROpcode.NUMERIC_DIFFERENCE,
    IROpcode.MULTIPLY,
    IROpcode.DIVIDE,
})
_VEC_BINARY_OPCODES_X2 = frozenset({
    IROpcode.VEC_ADD_F64X2,
    IROpcode.VEC_SUB_F64X2,
    IROpcode.VEC_MUL_F64X2,
    IROpcode.VEC_DIV_F64X2,
})
_VEC_BINARY_OPCODES_X4 = frozenset({
    IROpcode.VEC_ADD_F64X4,
    IROpcode.VEC_SUB_F64X4,
    IROpcode.VEC_MUL_F64X4,
    IROpcode.VEC_DIV_F64X4,
})
_VEC_BINARY_OPCODES = _VEC_BINARY_OPCODES_X2 | _VEC_BINARY_OPCODES_X4
_CONVERT_ALLOWED = frozenset({
    (IRType.TRIT, IRType.I64),
    (IRType.TRYTE, IRType.I64),
    (IRType.TRIT, IRType.F64),
    (IRType.TRYTE, IRType.F64),
    (IRType.I64, IRType.F64),
    (IRType.I64, IRType.TRYTE),
})
_VALID_RELATION_CODES = frozenset(range(6))
_CFG_BRANCH_OPCODES = frozenset({IROpcode.JUMP, IROpcode.BRANCH3})


class IRVerifier:
    def __init__(self) -> None:
        self.current_function: str | None = None
        self.current_block: str | None = None
        self.current_opcode: str | IROpcode | None = None
        self.static_string_ids: set[str] = set()

    def verify(self, module: IRModule) -> None:
        self.static_string_ids = self._collect_static_strings(module)
        functions: dict[str, IRFunction] = {}
        for function in module.functions:
            self.current_function = function.name
            self.current_block = None
            self.current_opcode = None
            if function.name in functions:
                self._error(
                    f"duplicate function '{function.name}'",
                    function.location,
                )
            functions[function.name] = function
        for function in module.functions:
            if function.external:
                if function.blocks:
                    self._error(
                        f"external function '{function.name}' must not have blocks",
                        function.location,
                    )
                continue
            self._verify_function(function, functions)

    def _collect_static_strings(self, module: IRModule) -> set[str]:
        result: set[str] = set()
        for index, entry in enumerate(module.static_strings):
            if entry.id in result:
                self._error(f"duplicate static string '{entry.id}'", None)
            expected = f"s{index}"
            if entry.id != expected:
                self._error(
                    f"static string '{entry.id}' must be ordered as '{expected}'",
                    None,
                )
            if not isinstance(entry.value, str):
                self._error(f"static string '{entry.id}' has invalid value", None)
            result.add(entry.id)
        return result

    def _verify_function(
        self,
        function: IRFunction,
        functions: dict[str, IRFunction],
    ) -> None:
        self.current_function = function.name
        self.current_block = None
        self.current_opcode = None
        blocks = self._collect_blocks(function)
        self.current_block = None
        register_types, register_map = self._collect_registers_and_map(function)
        self._verify_result_types(function)
        memory_objects = self._collect_memory(function)
        definitions = self._collect_definitions(function, register_types)

        self.current_block = None
        self.current_opcode = None
        block_names = set(blocks)
        for block in function.blocks:
            self.current_block = block.name
            for instruction in block.instructions:
                self.current_opcode = instruction.opcode
                self._verify_instruction(
                    instruction,
                    function,
                    functions,
                    block_names,
                    register_types,
                    memory_objects,
                    register_map,
                )

        self.current_block = None
        self.current_opcode = None
        if not (register_types.keys() <= definitions.keys()):
            undefined = sorted(set(register_types) - definitions.keys())
            rendered = ", ".join(f"r{register}" for register in undefined)
            self._error(
                f"function '{function.name}' has values without definitions: "
                f"{rendered}",
                function.location,
            )

        block_bits, dom_masks = self._compute_dominator_masks(function, blocks)
        self._verify_uses_dominate_masks(
            function,
            definitions,
            block_bits,
            dom_masks,
        )
        self.current_block = None
        self.current_opcode = None

    def _collect_blocks(self, function: IRFunction) -> dict[str, object]:
        blocks: dict[str, object] = {}
        for block in function.blocks:
            if block.name in blocks:
                self._error(
                    f"function '{function.name}' has duplicate block "
                    f"'{block.name}'",
                    block.location,
                )
            blocks[block.name] = block
        if "entry" not in blocks:
            self._error(
                f"function '{function.name}' has no entry block",
                function.location,
            )
        for block in function.blocks:
            self._verify_block_shape(function, block.name, block.instructions)
        return blocks

    def _collect_registers_and_map(
        self,
        function: IRFunction,
    ) -> tuple[dict[int, IRType], dict[int, IRRegister]]:
        register_types: dict[int, IRType] = {}
        register_map: dict[int, IRRegister] = {}
        for register in function.registers:
            if register.index in register_types:
                self._error(
                    f"duplicate value r{register.index}",
                    register.location,
                )
            if not isinstance(register.type, IRType):
                self._error(
                    f"invalid type for r{register.index}",
                    register.location,
                )
            register_types[register.index] = register.type
            register_map[register.index] = register
        return register_types, register_map

    def _collect_registers(self, function: IRFunction) -> dict[int, IRType]:
        return self._collect_registers_and_map(function)[0]

    def _verify_result_types(self, function: IRFunction) -> None:
        if not function.result_types:
            self._error(
                f"function '{function.name}' has no result types",
                function.location,
            )
        for index, result_type in enumerate(function.result_types):
            if not isinstance(result_type, IRType):
                self._error(
                    f"function '{function.name}' result cell {index} has invalid type",
                    function.location,
                )
            if result_type is IRType.REFERENCE:
                self._error(
                    "reference return values are not supported",
                    function.location,
                )

    def _collect_memory(
        self,
        function: IRFunction,
    ) -> dict[int, IRMemoryObject]:
        result: dict[int, IRMemoryObject] = {}
        for memory in function.memory_objects:
            if memory.index in result:
                self._error(
                    f"duplicate memory object m{memory.index}",
                    memory.location,
                )
            if not isinstance(memory.element_type, IRType):
                self._error(
                    f"memory object m{memory.index} has invalid element type",
                    memory.location,
                )
            if memory.element_type is IRType.REFERENCE:
                self._error(
                    "memory objects cannot contain references",
                    memory.location,
                )
            if memory.length <= 0:
                self._error(
                    f"memory object m{memory.index} has invalid length "
                    f"{memory.length}",
                    memory.location,
                )
            if memory.length > TRYTE_MAX + 1:
                self._error(
                    f"memory object m{memory.index} length {memory.length} "
                    f"exceeds indexable maximum {TRYTE_MAX + 1}",
                    memory.location,
                )
            result[memory.index] = memory
        return result

    def _collect_definitions(
        self,
        function: IRFunction,
        register_types: dict[int, IRType],
    ) -> dict[int, Definition]:
        definitions: dict[int, Definition] = {}
        parameter_names: set[str] = set()
        for parameter in function.parameters:
            if parameter.name in parameter_names:
                self._error(
                    f"duplicate IR parameter '{parameter.name}'",
                    parameter.location,
                )
            parameter_names.add(parameter.name)
            if register_types.get(parameter.register) is not parameter.type:
                self._error(
                    f"parameter '{parameter.name}' does not match register "
                    f"r{parameter.register}",
                    parameter.location,
                )
            if parameter.register in definitions:
                self._error(
                    f"redefinition of r{parameter.register}",
                    parameter.location,
                )
            definitions[parameter.register] = None

        for block in function.blocks:
            self.current_block = block.name
            for position, instruction in enumerate(block.instructions):
                self.current_opcode = instruction.opcode
                if not instruction.results:
                    continue
                for result in instruction.results:
                    if result not in register_types:
                        self._error(
                            f"instruction defines nonexistent value r{result}",
                            instruction.location,
                        )
                    if result in definitions:
                        self._error(
                            f"redefinition of r{result}",
                            instruction.location,
                        )
                    definitions[result] = (block.name, position)
        self.current_block = None
        self.current_opcode = None
        return definitions

    def _verify_block_shape(
        self,
        function: IRFunction,
        block_name: str,
        instructions: tuple[IRInstruction, ...],
    ) -> None:
        self.current_block = block_name
        self.current_opcode = None
        terminator_indices = [
            index
            for index, instruction in enumerate(instructions)
            if isinstance(instruction.opcode, IROpcode)
            and instruction.opcode in TERMINATOR_OPCODES
        ]
        if not terminator_indices:
            self._error(
                f"block '{block_name}' in function '{function.name}' "
                "has no terminator",
                function.location,
            )
        first = terminator_indices[0]
        if first != len(instructions) - 1:
            self._error(
                f"block '{block_name}' has an instruction after its terminator",
                instructions[first + 1].location,
            )
        if len(terminator_indices) != 1:
            self._error(
                f"block '{block_name}' has multiple terminators",
                instructions[terminator_indices[1]].location,
            )

    def _verify_instruction(
        self,
        instruction: IRInstruction,
        function: IRFunction,
        functions: dict[str, IRFunction],
        block_names: set[str],
        register_types: dict[int, IRType],
        memory_objects: dict[int, IRMemoryObject],
        register_map: dict[int, IRRegister] | None = None,
    ) -> None:
        if register_map is None:
            register_map = {r.index: r for r in function.registers}
        if not isinstance(instruction.opcode, IROpcode):
            name = str(instruction.opcode).lower()
            if "sub" in name:
                self._error(
                    "subtraction opcode is forbidden after lowering",
                    instruction.location,
                )
            if any(part in name for part in ("ptr", "address", "cast")):
                self._error(
                    "pointer/address opcodes are not supported",
                    instruction.location,
                )
            self._error(f"unknown IR opcode '{instruction.opcode}'", instruction.location)
        opcode = instruction.opcode

        def require_no_result() -> None:
            if instruction.results:
                self._error(
                    f"{opcode.value} cannot define a result",
                    instruction.location,
                )

        def require_result() -> tuple[int, IRType]:
            if len(instruction.results) != 1:
                self._error(f"{opcode.value} requires a result", instruction.location)
            result = instruction.results[0]
            return result, register_types[result]

        def require_operands(count: int) -> tuple[IRType, ...]:
            if len(instruction.operands) != count:
                self._error(
                    f"{opcode.value} expects {count} operand(s), got "
                    f"{len(instruction.operands)}",
                    instruction.location,
                )
            types: list[IRType] = []
            for operand in instruction.operands:
                try:
                    types.append(register_types[operand])
                except KeyError:
                    self._error(
                        f"use of nonexistent value r{operand}",
                        instruction.location,
                    )
            return tuple(types)

        if opcode is IROpcode.ADDRESS_OF:
            result, result_type = require_result()
            if result_type is not IRType.REFERENCE:
                self._error("address_of result must be a reference", instruction.location)
            if instruction.reference_target not in _ADDRESS_TARGET_TYPES:
                self._error("address_of requires a scalar reference target", instruction.location)
            if len(instruction.operands) > 1 or (instruction.memory is None and not instruction.operands):
                self._error("address_of requires a logical storage operand", instruction.location)
            if instruction.memory is not None:
                self._require_memory(instruction, memory_objects)
                if len(instruction.operands) == 1:
                    idx_t = register_types[instruction.operands[0]]
                    if idx_t is not IRType.TRYTE and idx_t is not IRType.I64:
                        self._error("address_of array index must be a tryte or i64", instruction.location)
            if instruction.operands:
                if register_types[instruction.operands[0]] is IRType.REFERENCE:
                    self._error("address_of cannot target a reference", instruction.location)
            return

        if opcode is IROpcode.AGGREGATE_ADDRESS_OF:
            result, result_type = require_result()
            if result_type is not IRType.REFERENCE:
                self._error("aggregate_address_of result must be a reference", instruction.location)
            if not instruction.reference_aggregate:
                self._error("aggregate_address_of requires a record identity", instruction.location)
            if instruction.reference_target is not None or instruction.reference_is_slice:
                self._error("aggregate_address_of cannot carry scalar or slice metadata", instruction.location)
            if len(instruction.operands) != len(instruction.aggregate_field_paths):
                self._error("aggregate_address_of field layout is inconsistent", instruction.location)
            if any(register_types[operand] is IRType.REFERENCE for operand in instruction.operands):
                self._error("aggregate_address_of fields cannot be references", instruction.location)
            return

        if opcode is IROpcode.AGGREGATE_FIELD_LOAD:
            _, result_type = require_result()
            operand_types = require_operands(1)
            if operand_types != (IRType.REFERENCE,):
                self._error("aggregate_field_load requires an aggregate reference", instruction.location)
            if not instruction.reference_aggregate or not instruction.aggregate_field_path:
                self._error("aggregate_field_load requires aggregate identity and field path", instruction.location)
            aggregate_register = register_map[instruction.operands[0]]
            if aggregate_register.reference_aggregate != instruction.reference_aggregate:
                self._error("aggregate_field_load identity does not match reference", instruction.location)
            if result_type is IRType.REFERENCE:
                self._error("aggregate_field_load cannot produce a reference", instruction.location)
            return

        if opcode is IROpcode.AGGREGATE_FIELD_ADDRESS:
            _, result_type = require_result()
            operand_types = require_operands(1)
            if result_type is not IRType.REFERENCE or operand_types != (IRType.REFERENCE,):
                self._error("aggregate_field_address requires a reference result and operand", instruction.location)
            if not instruction.reference_aggregate or not instruction.aggregate_field_path:
                self._error("aggregate_field_address requires aggregate identity and field path", instruction.location)
            if instruction.reference_target not in _ADDRESS_TARGET_TYPES:
                self._error("aggregate_field_address requires a supported field type", instruction.location)
            aggregate_register = register_map[instruction.operands[0]]
            if aggregate_register.reference_aggregate != instruction.reference_aggregate:
                self._error("aggregate_field_address identity does not match reference", instruction.location)
            if instruction.reference_mutable:
                self._error("aggregate_field_address cannot create a mutable aggregate field borrow", instruction.location)
            return

        if opcode is IROpcode.SLICE_LENGTH:
            result, result_type = require_result()
            operand_types = require_operands(2)
            if result_type is not IRType.I64 or operand_types[0] is not IRType.REFERENCE or operand_types[1] is not IRType.I64:
                self._error("slice_length requires a reference and returns i64", instruction.location)
            ref = register_map[instruction.operands[0]]
            if not ref.reference_is_slice:
                self._error("slice_length requires a slice reference", instruction.location)
            return

        if opcode is IROpcode.SLICE_LOAD:
            _, result_type = require_result()
            operand_types = require_operands(3)
            if operand_types[0] is not IRType.REFERENCE or operand_types[1] is not IRType.I64 or (operand_types[2] is not IRType.TRYTE and operand_types[2] is not IRType.I64):
                self._error("slice_load requires a slice reference and index", instruction.location)
            if instruction.reference_target is not result_type:
                self._error("slice_load result does not match element type", instruction.location)
            ref = register_map[instruction.operands[0]]
            if not ref.reference_is_slice:
                self._error("slice_load requires a slice reference", instruction.location)
            return

        if opcode is IROpcode.SLICE_STORE:
            require_no_result()
            operand_types = require_operands(4)
            if operand_types[0] is not IRType.REFERENCE or operand_types[1] is not IRType.I64 or (operand_types[2] is not IRType.TRYTE and operand_types[2] is not IRType.I64):
                self._error("slice_store requires a slice reference and index", instruction.location)
            ref = register_map[instruction.operands[0]]
            if not ref.reference_is_slice or not ref.reference_mutable:
                self._error("slice_store requires a mutable slice reference", instruction.location)
            if instruction.reference_target is not operand_types[3]:
                self._error("slice_store value does not match element type", instruction.location)
            return

        if opcode is IROpcode.SLICE_NO_ALIAS:
            _, result_type = require_result()
            operand_types = require_operands(4)
            if result_type is not IRType.TRIT:
                self._error("slice_no_alias result must be trit", instruction.location)
            if tuple(operand_types) != (IRType.REFERENCE, IRType.I64, IRType.REFERENCE, IRType.I64):
                self._error(f"slice_no_alias requires two (reference, i64) slice pairs, got {operand_types}", instruction.location)
            return

        if opcode in {IROpcode.VEC_CPU_HAS_SSE2, IROpcode.VEC_CPU_HAS_AVX2, IROpcode.VEC_CPU_HAS_FMA}:
            _, result_type = require_result()
            require_operands(0)
            if result_type is not IRType.TRIT:
                self._error(f"{opcode.value} result must be trit", instruction.location)
            return

        if opcode is IROpcode.VEC_ZEROUPPER:
            require_no_result()
            require_operands(0)
            return

        if opcode in {IROpcode.VEC_LOAD_F64X2, IROpcode.VEC_LOAD_F64X4}:
            vec_type = IRType.F64X2 if opcode is IROpcode.VEC_LOAD_F64X2 else IRType.F64X4
            _, result_type = require_result()
            operand_types = require_operands(3)
            if result_type is not vec_type:
                self._error(f"{opcode.value} result must be {vec_type.value}", instruction.location)
            if operand_types[0] is not IRType.REFERENCE or operand_types[1] is not IRType.I64 or (operand_types[2] is not IRType.TRYTE and operand_types[2] is not IRType.I64):
                self._error(f"{opcode.value} requires a slice reference, length, and index", instruction.location)
            ref = register_map[instruction.operands[0]]
            if not ref.reference_is_slice or ref.reference_target is not IRType.F64:
                self._error(f"{opcode.value} requires an f64 slice reference", instruction.location)
            return

        if opcode in {IROpcode.VEC_STORE_F64X2, IROpcode.VEC_STORE_F64X4}:
            vec_type = IRType.F64X2 if opcode is IROpcode.VEC_STORE_F64X2 else IRType.F64X4
            require_no_result()
            operand_types = require_operands(4)
            if operand_types[0] is not IRType.REFERENCE or operand_types[1] is not IRType.I64 or (operand_types[2] is not IRType.TRYTE and operand_types[2] is not IRType.I64) or operand_types[3] is not vec_type:
                self._error(f"{opcode.value} requires mutable f64 slice, length, index, and {vec_type.value} value", instruction.location)
            ref = register_map[instruction.operands[0]]
            if not ref.reference_is_slice or not ref.reference_mutable or ref.reference_target is not IRType.F64:
                self._error(f"{opcode.value} requires a mutable f64 slice reference", instruction.location)
            return

        if opcode in {IROpcode.VEC_SPLAT_F64X2, IROpcode.VEC_SPLAT_F64X4}:
            vec_type = IRType.F64X2 if opcode is IROpcode.VEC_SPLAT_F64X2 else IRType.F64X4
            _, result_type = require_result()
            operand_types = require_operands(1)
            if result_type is not vec_type or operand_types[0] is not IRType.F64:
                self._error(f"{opcode.value} requires f64 -> {vec_type.value}", instruction.location)
            return

        if opcode in _VEC_BINARY_OPCODES:
            vec_type = IRType.F64X2 if opcode in _VEC_BINARY_OPCODES_X2 else IRType.F64X4
            _, result_type = require_result()
            operand_types = require_operands(2)
            if result_type is not vec_type or tuple(operand_types) != (vec_type, vec_type):
                self._error(f"{opcode.value} requires ({vec_type.value}, {vec_type.value}) -> {vec_type.value}", instruction.location)
            return

        if opcode is IROpcode.VEC_FMA_F64X4:
            _, result_type = require_result()
            operand_types = require_operands(3)
            if result_type is not IRType.F64X4 or tuple(operand_types) != (IRType.F64X4, IRType.F64X4, IRType.F64X4):
                self._error("vec_fma_f64x4 requires (f64x4, f64x4, f64x4) -> f64x4", instruction.location)
            return

        if opcode in {IROpcode.VEC_REDUCE_ADD_F64X2, IROpcode.VEC_REDUCE_ADD_F64X4}:
            vec_type = IRType.F64X2 if opcode is IROpcode.VEC_REDUCE_ADD_F64X2 else IRType.F64X4
            _, result_type = require_result()
            operand_types = require_operands(1)
            if result_type is not IRType.F64 or operand_types[0] is not vec_type:
                self._error(f"{opcode.value} requires {vec_type.value} -> f64", instruction.location)
            return

        if opcode in {IROpcode.VEC_ORDERED_ADD_F64X2, IROpcode.VEC_ORDERED_ADD_F64X4}:
            vec_type = IRType.F64X2 if opcode is IROpcode.VEC_ORDERED_ADD_F64X2 else IRType.F64X4
            _, result_type = require_result()
            operand_types = require_operands(2)
            if result_type is not IRType.F64 or tuple(operand_types) != (IRType.F64, vec_type):
                self._error(f"{opcode.value} requires (f64, {vec_type.value}) -> f64", instruction.location)
            return

        if opcode is IROpcode.REFERENCE_LOAD:
            _, result_type = require_result()
            operand_types = require_operands(1)
            if operand_types[0] is not IRType.REFERENCE:
                self._error("reference_load requires a reference operand", instruction.location)
            if instruction.reference_target is not None and result_type is not instruction.reference_target:
                self._error("reference_load result does not match target type", instruction.location)
            return

        if opcode is IROpcode.REFERENCE_STORE:
            require_no_result()
            operand_types = require_operands(2)
            if operand_types[0] is not IRType.REFERENCE:
                self._error("reference_store requires a reference operand", instruction.location)
            reference_register = register_map[instruction.operands[0]]
            if not reference_register.reference_mutable or instruction.reference_mutable is False:
                self._error("reference_store requires a mutable reference", instruction.location)
            if instruction.reference_target is not None and reference_register.reference_target is not instruction.reference_target:
                self._error("reference_store target type does not match reference", instruction.location)
            if len(instruction.operands) == 2 and instruction.operands[1] in register_types:
                value_type = register_types[instruction.operands[1]]
                if instruction.reference_target is not None and value_type is not instruction.reference_target:
                    self._error("reference_store value does not match target type", instruction.location)
            return

        if opcode is IROpcode.CONST:
            _, result_type = require_result()
            require_operands(0)
            if result_type is IRType.STRING:
                self._error("const cannot produce string values", instruction.location)
            if result_type in _DYNAMIC_IR_TYPES:
                self._error("const cannot produce dynamic values", instruction.location)
            if result_type is IRType.REFERENCE:
                self._error("const cannot produce reference values", instruction.location)
            if instruction.immediate is None:
                self._error("const requires an immediate", instruction.location)
            if instruction.static_string is not None:
                self._error("const must not have a static string id", instruction.location)
            try:
                assert instruction.immediate is not None
                if result_type is IRType.I64:
                    validate_i64(instruction.immediate)
                elif result_type is IRType.F64:
                    validate_f64(instruction.immediate)
                else:
                    validate(instruction.immediate, WIDTH_MAP[result_type])
            except (TernaryRangeError, NumericError, TypeError, ValueError) as error:
                self._error(str(error), instruction.location)
            return

        if opcode is IROpcode.CONST_STR:
            _, result_type = require_result()
            require_operands(0)
            if result_type is not IRType.STRING:
                self._error("const_str result must have type string", instruction.location)
            if instruction.static_string is None:
                self._error("const_str requires a static string id", instruction.location)
            if instruction.static_string not in self.static_string_ids:
                self._error(
                    f"const_str references unknown static string "
                    f"'{instruction.static_string}'",
                    instruction.location,
                )
            if instruction.immediate is not None:
                self._error("const_str must not have an immediate", instruction.location)
            return

        if opcode is IROpcode.MOVE:
            _, result_type = require_result()
            operand_types = require_operands(1)
            self._require_same_types(
                (result_type, *operand_types),
                opcode,
                instruction.location,
            )
            return

        if opcode is IROpcode.INVERT:
            _, result_type = require_result()
            operand_types = require_operands(1)
            self._require_same_types(
                (result_type, *operand_types),
                opcode,
                instruction.location,
            )
            if result_type is IRType.STRING:
                self._error("invert does not support string values", instruction.location)
            if result_type in _DYNAMIC_IR_TYPES:
                self._error("invert does not support dynamic values", instruction.location)
            if result_type is IRType.REFERENCE:
                self._error("invert does not support reference values", instruction.location)
            return

        if opcode in _BINARY_ARITH_OPCODES:
            _, result_type = require_result()
            operand_types = require_operands(2)
            self._require_same_types(
                (result_type, *operand_types),
                opcode,
                instruction.location,
            )
            if result_type is IRType.STRING or result_type is IRType.REFERENCE:
                self._error(
                    f"{opcode.value} does not support {result_type.value} values",
                    instruction.location,
                )
            if (
                opcode in _MUL_DIV_DIFF_OPCODES
                and result_type is not IRType.I64
                and result_type is not IRType.F64
            ):
                self._error(f"{opcode.value} requires i64 or f64 values", instruction.location)
            if (
                (opcode is IROpcode.MINIMUM or opcode is IROpcode.MAXIMUM)
                and (result_type is IRType.I64 or result_type is IRType.F64)
            ):
                self._error(f"{opcode.value} is balanced-ternary only", instruction.location)
            return

        if opcode is IROpcode.RELATE:
            _, result_type = require_result()
            operand_types = require_operands(2)
            if result_type is not IRType.TRIT:
                self._error("relate result must have type trit", instruction.location)
            self._require_same_types(operand_types, "relate operands", instruction.location)
            if not operand_types or operand_types[0] not in _NUMERIC_RELATE_TYPES:
                self._error("relate requires scalar numeric operands", instruction.location)
            if not isinstance(instruction.immediate, int) or instruction.immediate not in _VALID_RELATION_CODES:
                self._error("relate requires relation code 0..5", instruction.location)
            return

        if opcode is IROpcode.CONVERT:
            _, result_type = require_result()
            operand_types = require_operands(1)
            source_type = operand_types[0]
            if (source_type, result_type) not in _CONVERT_ALLOWED:
                self._error(
                    f"unsupported explicit conversion {source_type.value} -> {result_type.value}",
                    instruction.location,
                )
            if result_type in _DYNAMIC_IR_TYPES:
                self._error(
                    f"{opcode.value} does not support dynamic values",
                    instruction.location,
                )
            if result_type is IRType.REFERENCE:
                self._error(f"{opcode.value} does not support reference values", instruction.location)
            return

        if opcode is IROpcode.COMPARE:
            _, result_type = require_result()
            operand_types = require_operands(2)
            if result_type is not IRType.TRIT:
                self._error("compare result must have type trit", instruction.location)
            self._require_same_types(
                operand_types,
                "compare operands",
                instruction.location,
            )
            if operand_types and operand_types[0] is IRType.STRING:
                self._error("compare does not support string values", instruction.location)
            if operand_types and operand_types[0] in _DYNAMIC_IR_TYPES:
                self._error("compare does not support dynamic values", instruction.location)
            if operand_types and operand_types[0] is IRType.REFERENCE:
                self._error("compare does not support reference values", instruction.location)
            return

        if opcode is IROpcode.CALL:
            operand_types = require_operands(len(instruction.operands))
            if instruction.callee is None:
                self._error("call requires a function name", instruction.location)
            callee = functions.get(instruction.callee or "")
            builtin = DYNAMIC_BUILTIN_SIGNATURES.get(instruction.callee or "")
            if builtin is None:
                builtin = BITWISE_INTRINSIC_SIGNATURES.get(instruction.callee or "")
            if builtin is None:
                builtin = composite_vector_runtime_signature(instruction.callee or "")
            if callee is None and builtin is None:
                self._error(
                    f"call to nonexistent function '{instruction.callee}'",
                    instruction.location,
                )
            expected_types = (
                tuple(parameter.type for parameter in callee.parameters)
                if callee is not None
                else builtin[0]
            )
            if len(operand_types) != len(expected_types):
                self._error(
                    f"call to '{instruction.callee}' expects {len(expected_types)} "
                    f"argument(s), got {len(operand_types)}",
                    instruction.location,
                )
            if operand_types != expected_types:
                self._error(
                    f"call to '{instruction.callee}' has incompatible argument types",
                    instruction.location,
                )
            if callee is not None:
                for operand, parameter in zip(instruction.operands, callee.parameters, strict=True):
                    actual = register_map[operand]
                    if actual.reference_aggregate != parameter.reference_aggregate:
                        self._error(
                            f"call to '{instruction.callee}' has incompatible reference identity",
                            instruction.location,
                        )
            if instruction.results:
                expected_results = callee.result_types if callee is not None else builtin[1]
                if len(instruction.results) != len(expected_results):
                    self._error(
                        f"call result count {len(instruction.results)} does not "
                        f"match '{instruction.callee}' result width "
                        f"{len(expected_results)}",
                        instruction.location,
                    )
                result_types = tuple(register_types[result] for result in instruction.results)
                if result_types != expected_results:
                    rendered = ", ".join(type_name.value for type_name in result_types)
                    expected = ", ".join(type_name.value for type_name in expected_results)
                    self._error(
                        f"call results have types [{rendered}]; "
                        f"'{callee.name}' returns [{expected}]",
                        instruction.location,
                    )
            return

        if opcode is IROpcode.LOAD:
            _, result_type = require_result()
            operand_types = require_operands(1)
            memory = self._require_memory(instruction, memory_objects)
            if operand_types[0] is not IRType.TRYTE and operand_types[0] is not IRType.I64:
                self._error("load index must have type tryte or i64", instruction.location)
            if result_type is not memory.element_type:
                self._error(
                    f"load result has type {result_type.value}; memory "
                    f"m{memory.index} contains {memory.element_type.value}",
                    instruction.location,
                )
            return

        if opcode is IROpcode.STORE:
            require_no_result()
            operand_types = require_operands(2)
            memory = self._require_memory(instruction, memory_objects)
            if operand_types[0] is not IRType.TRYTE and operand_types[0] is not IRType.I64:
                self._error("store index must have type tryte or i64", instruction.location)
            if operand_types[1] is not memory.element_type:
                self._error(
                    f"store value has type {operand_types[1].value}; memory "
                    f"m{memory.index} contains {memory.element_type.value}",
                    instruction.location,
                )
            if not memory.mutable and not instruction.initialization:
                self._error(
                    f"store to immutable memory m{memory.index} is not initialization",
                    instruction.location,
                )
            return

        if opcode is IROpcode.RETURN:
            require_no_result()
            if function.return_type is not function.result_types[0]:
                self._error(
                    f"function '{function.name}' return_type does not match "
                    "first result type",
                    instruction.location,
                )
            operand_types = require_operands(len(instruction.operands))
            if len(operand_types) != len(function.result_types):
                self._error(
                    f"return result count {len(operand_types)} does not match "
                    f"function result width {len(function.result_types)}",
                    instruction.location,
                )
            for index, (actual, expected) in enumerate(
                zip(operand_types, function.result_types, strict=True)
            ):
                if actual is not expected:
                    self._error(
                        f"return cell {index} has type {actual.value}; "
                        f"function result cell is {expected.value}",
                        instruction.location,
                    )
            return

        if opcode is IROpcode.JUMP:
            require_no_result()
            require_operands(0)
            self._verify_targets(instruction, 1, block_names)
            return

        if opcode is IROpcode.BRANCH3:
            require_no_result()
            operand_types = require_operands(1)
            if operand_types[0] is not IRType.TRIT:
                self._error("branch3 condition must be trit", instruction.location)
            self._verify_targets(instruction, 3, block_names)
            if len(set(instruction.targets)) != 3:
                self._error(
                    "branch3 destinations must be distinct",
                    instruction.location,
                )
            return

        self._error(f"unhandled IR opcode '{opcode.value}'", instruction.location)

    def _require_memory(
        self,
        instruction: IRInstruction,
        memory_objects: dict[int, IRMemoryObject],
    ) -> IRMemoryObject:
        if instruction.memory is None:
            self._error(
                f"{instruction.opcode.value} requires a memory object",
                instruction.location,
            )
        try:
            return memory_objects[instruction.memory]  # type: ignore[index]
        except KeyError:
            self._error(
                f"reference to nonexistent memory object m{instruction.memory}",
                instruction.location,
            )

    def _verify_targets(
        self,
        instruction: IRInstruction,
        count: int,
        block_names: set[str],
    ) -> None:
        if len(instruction.targets) != count:
            self._error(
                f"{instruction.opcode.value} expects {count} target(s), got "
                f"{len(instruction.targets)}",
                instruction.location,
            )
        for target in instruction.targets:
            if target not in block_names:
                self._error(
                    f"jump to nonexistent block '{target}'",
                    instruction.location,
                )

    def _compute_dominator_masks(
        self,
        function: IRFunction,
        blocks: dict[str, object],
    ) -> tuple[dict[str, int], dict[str, int]]:
        successors: dict[str, tuple[str, ...]] = {}
        predecessors: dict[str, list[str]] = {name: [] for name in blocks}
        for block in function.blocks:
            terminator = block.instructions[-1]
            if terminator.opcode in _CFG_BRANCH_OPCODES:
                targets = terminator.targets
                if len(targets) > 1:
                    targets = tuple(dict.fromkeys(targets))
            else:
                targets = ()
            successors[block.name] = targets
            for target in targets:
                predecessors[target].append(block.name)

        # Iterative DFS postorder -> Reverse Postorder for rapid bitmask convergence.
        postorder: list[str] = []
        visited: set[str] = {"entry"}
        stack: list[tuple[str, tuple[str, ...], int]] = [
            ("entry", successors["entry"], 0)
        ]
        while stack:
            node, succs, idx = stack[-1]
            if idx < len(succs):
                stack[-1] = (node, succs, idx + 1)
                succ = succs[idx]
                if succ not in visited:
                    visited.add(succ)
                    stack.append((succ, successors[succ], 0))
            else:
                stack.pop()
                postorder.append(node)

        rpo = list(reversed(postorder))
        block_bits = {name: (1 << idx) for idx, name in enumerate(rpo)}
        entry_bit = block_bits["entry"]
        all_mask = (1 << len(rpo)) - 1
        dom_masks = {
            name: (entry_bit if name == "entry" else all_mask)
            for name in rpo
        }
        rpo_preds = {
            name: tuple(pred for pred in predecessors[name] if pred in block_bits)
            for name in rpo[1:]
        }
        changed = True
        while changed:
            changed = False
            for name in rpo[1:]:
                preds = rpo_preds[name]
                if not preds:
                    shared = 0
                else:
                    shared = dom_masks[preds[0]]
                    for pred in preds[1:]:
                        shared &= dom_masks[pred]
                updated = shared | block_bits[name]
                if updated != dom_masks[name]:
                    dom_masks[name] = updated
                    changed = True
        return block_bits, dom_masks

    def _compute_dominators(
        self,
        function: IRFunction,
        blocks: dict[str, object],
    ) -> tuple[set[str], dict[str, set[str]]]:
        block_bits, dom_masks = self._compute_dominator_masks(function, blocks)
        reachable = set(block_bits)
        dominators = {
            name: {cand for cand, bit in block_bits.items() if mask & bit}
            for name, mask in dom_masks.items()
        }
        return reachable, dominators

    def _verify_uses_dominate_masks(
        self,
        function: IRFunction,
        definitions: dict[int, Definition],
        block_bits: dict[str, int],
        dom_masks: dict[str, int],
    ) -> None:
        for block in function.blocks:
            block_name = block.name
            self.current_block = block_name
            block_dom_mask = dom_masks.get(block_name)
            for position, instruction in enumerate(block.instructions):
                self.current_opcode = instruction.opcode
                for operand in instruction.operands:
                    definition = definitions.get(operand)
                    if definition is None:
                        if operand in definitions:  # Parameter.
                            continue
                        self._error(
                            f"use of nonexistent value r{operand}",
                            instruction.location,
                        )
                    assert definition is not None
                    definition_block, definition_position = definition
                    if definition_block == block_name:
                        if definition_position >= position:
                            self._error(
                                f"definition of r{operand} does not precede its use "
                                f"in block '{block_name}'",
                                instruction.location,
                            )
                        continue
                    if block_dom_mask is None:
                        self._error(
                            f"definition of r{operand} does not dominate "
                            f"unreachable block '{block_name}'",
                            instruction.location,
                        )
                    def_bit = block_bits.get(definition_block, 0)
                    if (block_dom_mask & def_bit) == 0:
                        self._error(
                            f"definition of r{operand} in block "
                            f"'{definition_block}' does not dominate block "
                            f"'{block_name}'",
                            instruction.location,
                        )

    def _verify_uses_dominate(
        self,
        function: IRFunction,
        definitions: dict[int, Definition],
        reachable: set[str],
        dominators: dict[str, set[str]],
    ) -> None:
        block_bits = {name: (1 << idx) for idx, name in enumerate(reachable)}
        dom_masks = {
            name: sum(block_bits[dom] for dom in doms)
            for name, doms in dominators.items()
        }
        self._verify_uses_dominate_masks(function, definitions, block_bits, dom_masks)

    def _require_same_types(
        self,
        types: tuple[IRType, ...],
        subject: str | IROpcode,
        location: SourceLocation | None,
    ) -> None:
        if types and any(type_name is not types[0] for type_name in types[1:]):
            subject_str = subject.value if isinstance(subject, IROpcode) else subject
            rendered = ", ".join(type_name.value for type_name in types)
            self._error(f"{subject_str} type mismatch ({rendered})", location)

    def _error(self, message: str, location: SourceLocation | None) -> None:
        opcode = (
            self.current_opcode.value
            if isinstance(self.current_opcode, IROpcode)
            else self.current_opcode
        )
        raise IRVerificationError(
            message,
            location,
            diagnostic_context={
                "function": self.current_function,
                "block": self.current_block,
                "opcode": opcode,
            },
        )


def verify_ir(module: IRModule) -> None:
    IRVerifier().verify(module)
