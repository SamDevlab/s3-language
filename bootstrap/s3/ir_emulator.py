"""Conservative hosted execution for reference-aware S3 IR."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import repeat

from .ir import (
    BITWISE_INTRINSIC_SIGNATURES,
    DYNAMIC_BUILTIN_SIGNATURES,
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRType,
    composite_vector_runtime_signature,
)
try:
    from .dynamic import (
        BufferBoundsError,
        DynamicBytes,
        DynamicText,
        DynamicVector,
        DynamicCompositeVector,
        DynamicMap,
        DynamicTextMap,
        DynamicSet,
        bytes_from_text,
        bytes_new,
        f64_vector_new,
        i64_vector_new,
        tryte_vector_new,
        text_from_bytes,
        text_new,
    )
except ImportError:
    class BufferBoundsError(RuntimeError):
        pass

    class _MissingDynamic:
        pass

    DynamicBytes = DynamicText = DynamicVector = DynamicCompositeVector = (
        DynamicMap
    ) = DynamicTextMap = DynamicSet = _MissingDynamic  # type: ignore[misc,assignment]

    def _unavailable_dynamic(*_args, **_kwargs):
        raise RuntimeError("dynamic Host Extension collections are not packaged in the slim browser wheel")

    bytes_from_text = bytes_new = f64_vector_new = i64_vector_new = (
        tryte_vector_new
    ) = text_from_bytes = text_new = _unavailable_dynamic
from .host_services import HostExecutionContext, SourceResourceRuntime
from .ternary import add, compare, invert, tritwise_max, tritwise_min, TernaryRangeError, TernaryWidth, validate
from .verifier import verify_ir
from .numeric import (
    I64_MAX, I64_MIN,
    NumericError, NumericValue, checked_i64_add, checked_i64_sub, checked_i64_mul,
    checked_i64_div, checked_i64_neg, checked_i64_to_tryte,
    checked_f64_trunc_i64, f64_abs, f64_min, f64_max, f64_copysign,
    sqrt_f64, validate_f64, validate_i64,
)

_ARITH_OPS = frozenset((IROpcode.ADD, IROpcode.NUMERIC_DIFFERENCE, IROpcode.MULTIPLY, IROpcode.DIVIDE))
_MINMAX_OPS = frozenset((IROpcode.MINIMUM, IROpcode.MAXIMUM))
_COMPARE_SCALAR_TYPES = frozenset((IRType.I64, IRType.F64))
_VEC_CPU_OPS = frozenset((IROpcode.VEC_CPU_HAS_SSE2, IROpcode.VEC_CPU_HAS_AVX2, IROpcode.VEC_CPU_HAS_FMA))
_VEC_LOAD_OPS = frozenset((IROpcode.VEC_LOAD_F64X2, IROpcode.VEC_LOAD_F64X4))
_VEC_STORE_OPS = frozenset((IROpcode.VEC_STORE_F64X2, IROpcode.VEC_STORE_F64X4))
_VEC_SPLAT_OPS = frozenset((IROpcode.VEC_SPLAT_F64X2, IROpcode.VEC_SPLAT_F64X4))
_VEC_ADD_OPS = frozenset((IROpcode.VEC_ADD_F64X2, IROpcode.VEC_ADD_F64X4))
_VEC_SUB_OPS = frozenset((IROpcode.VEC_SUB_F64X2, IROpcode.VEC_SUB_F64X4))
_VEC_MUL_OPS = frozenset((IROpcode.VEC_MUL_F64X2, IROpcode.VEC_MUL_F64X4))
_VEC_DIV_OPS = frozenset((IROpcode.VEC_DIV_F64X2, IROpcode.VEC_DIV_F64X4))
_VEC_ORDERED_ADD_OPS = frozenset((IROpcode.VEC_ORDERED_ADD_F64X2, IROpcode.VEC_ORDERED_ADD_F64X4))
_F64_VEC_TYPES = frozenset((IRType.F64X2, IRType.F64X4))
_BUILTIN_NAME_CACHE: dict[str, bool] = {}
_COMPOSITE_VEC_SPEC_CACHE: dict[str, tuple[str, tuple[str, ...], str, int]] = {}


class IRExecutionError(RuntimeError):
    pass


@dataclass(slots=True)
class _Cell:
    value: object = None
    initialized: bool = False
    mutable: bool = True


@dataclass(frozen=True, slots=True)
class ReferenceValue:
    cell: _Cell
    offset: int
    mutable: bool


@dataclass(frozen=True, slots=True)
class SliceValue:
    cells: tuple[_Cell, ...]
    offset: int
    length: int
    mutable: bool


@dataclass(frozen=True, slots=True)
class AggregateReferenceValue:
    """Read-only view of one nominal record's existing storage cells."""

    aggregate_type: str
    fields: tuple[tuple[tuple[str, ...], _Cell], ...]
    mutable: bool

    def field(self, path: tuple[str, ...]) -> _Cell:
        for candidate, cell in self.fields:
            if candidate == path:
                return cell
        raise IRExecutionError(
            f"aggregate '{self.aggregate_type}' has no field '{'.'.join(path)}'"
        )


@dataclass(slots=True)
class _Frame:
    function: IRFunction
    registers: dict[int, _Cell]
    memory: dict[int, list[_Cell]]
    register_types: dict[int, IRType]
    memory_types: dict[int, IRType]
    block: str = "entry"
    index: int = 0


def _width(type_name: IRType) -> TernaryWidth:
    return TernaryWidth.TRIT if type_name is IRType.TRIT else TernaryWidth.TRYTE


def execute_ir(
    module: IRModule,
    entry: str = "main",
    optimization: object = None,
    *,
    host_context: HostExecutionContext | None = None,
    arguments: Sequence[object] = (),
    verify: bool = True,
    max_frames: int | None = None,
    max_instructions: int | None = None,
) -> object:
    """Execute one IR function, optionally passing numeric slice arguments.

    Slice values are copied into hosted cells for the duration of the call.
    Mutable slices are copied back even if execution raises, matching the
    interpreter's ordinary mutation behavior while keeping host buffers out of
    the IR representation.
    """

    if verify:
        verify_ir(module)
    functions = {function.name: function for function in module.functions}
    if entry not in functions:
        raise IRExecutionError(f"missing entry function '{entry}'")
    context = HostExecutionContext() if host_context is None else host_context
    if not isinstance(context, HostExecutionContext):
        raise IRExecutionError("host_context must be a HostExecutionContext")
    static_strings = {item.id: item.value for item in module.static_strings}
    function = functions[entry]
    if not isinstance(arguments, Sequence):
        raise IRExecutionError("arguments must be a sequence")
    hidden_slice_lengths = sum(
        parameter.reference_is_slice
        and parameter.slice_length_register is not None
        for parameter in function.parameters
    )
    source_parameter_count = len(function.parameters) - hidden_slice_lengths
    if len(arguments) != source_parameter_count:
        raise IRExecutionError(
            f"entry '{entry}' expects {source_parameter_count} arguments, got {len(arguments)}"
        )

    marshalled: list[object] = []
    mutable_slices: list[tuple[object, tuple[_Cell, ...]]] = []
    source_index = 0
    parameter_index = 0
    while parameter_index < len(function.parameters):
        parameter = function.parameters[parameter_index]
        argument = arguments[source_index]
        source_index += 1
        if not parameter.reference_is_slice:
            marshalled.append(argument)
            parameter_index += 1
            continue
        try:
            count = len(argument)  # type: ignore[arg-type]
            values = tuple(argument[index] for index in range(count))  # type: ignore[index]
        except (TypeError, IndexError, KeyError) as error:
            raise IRExecutionError(
                f"argument '{parameter.name}' must be an indexable numeric slice"
            ) from error
        if parameter.reference_mutable and not callable(
            getattr(argument, "__setitem__", None)
        ):
            raise IRExecutionError(
                f"argument '{parameter.name}' must be a mutable sequence"
            )
        target_type = parameter.reference_target
        if target_type is None:
            raise IRExecutionError("slice parameter has no element type")
        cells = tuple(
            _Cell(
                value=_coerce_host_slice_value(value, target_type),
                initialized=True,
                mutable=parameter.reference_mutable,
            )
            for value in values
        )
        marshalled.append(
            SliceValue(cells, 0, count, parameter.reference_mutable)
        )
        parameter_index += 1
        if parameter.slice_length_register is not None:
            if parameter_index >= len(function.parameters):
                raise IRExecutionError("slice parameter is missing its length ABI value")
            length_parameter = function.parameters[parameter_index]
            if (
                length_parameter.register != parameter.slice_length_register
                or length_parameter.type is not IRType.I64
            ):
                raise IRExecutionError("slice parameter length ABI is inconsistent")
            marshalled.append(count)
            parameter_index += 1
        if parameter.reference_mutable:
            mutable_slices.append((argument, cells))

    if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
        raise IRExecutionError("max_frames must be a positive integer")
    if max_instructions is not None and (isinstance(max_instructions, bool) or not isinstance(max_instructions, int) or max_instructions < 1):
        raise IRExecutionError("max_instructions must be a positive integer")
    limit_state = [1, 0, max_frames, max_instructions] if (max_frames is not None or max_instructions is not None) else None
    try:
        return _execute_function(
            functions,
            function,
            tuple(marshalled),
            (),
            static_strings,
            context,
            _limit_state=limit_state,
        )
    finally:
        for target, cells in mutable_slices:
            for index, cell in enumerate(cells):
                target[index] = cell.value  # type: ignore[index]


def _coerce_host_slice_value(value: object, target: IRType) -> object:
    if target is IRType.I64:
        return validate_i64(value)
    if target is IRType.F64:
        return validate_f64(value)
    if target is IRType.TRYTE:
        return validate(value, TernaryWidth.TRYTE)
    if target is IRType.TRIT:
        return validate(value, TernaryWidth.TRIT)
    raise IRExecutionError(f"host slices do not support element type {target.value}")


def _make_limited_observer(limit_state: list, prev_obs):
    lim_inst = limit_state[3]

    def _limited_obs(fn, bname, bidx):
        step = limit_state[1] + 1
        if step > lim_inst:
            raise IRExecutionError(
                f"instruction limit {lim_inst} exceeded in function '{fn.name}'"
            )
        limit_state[1] = step
        if prev_obs is not None:
            prev_obs(fn, bname, bidx)

    return _limited_obs


def _execute_function(
    functions,
    function,
    arguments,
    caller,
    static_strings,
    host_context,
    execution_observer=None,
    _fn_cache=None,
    _limit_state=None,
):
    if execution_observer is not None:
        execution_observer.function_call(caller, function)
    if _fn_cache is None:
        _fn_cache = {}
    fn_key = id(function)
    cached = _fn_cache.get(fn_key)
    if cached is None:
        reg_indices = tuple(r.index for r in function.registers)
        n_regs = len(reg_indices)
        contiguous = reg_indices == tuple(range(n_regs))
        if contiguous:
            register_types = tuple(r.type for r in function.registers)
        else:
            register_types = {r.index: r.type for r in function.registers}
        mem_specs = tuple((obj.index, obj.length, obj.mutable) for obj in function.memory_objects)
        memory_types = {obj.index: obj.element_type for obj in function.memory_objects}
        param_regs = tuple(p.register for p in function.parameters)
        blocks = {block.name: block.instructions for block in function.blocks}
        cached = (contiguous, n_regs, reg_indices, register_types, mem_specs, memory_types, param_regs, blocks)
        _fn_cache[fn_key] = cached
    else:
        contiguous, n_regs, reg_indices, register_types, mem_specs, memory_types, param_regs, blocks = cached

    if contiguous:
        registers = list(map(_Cell, repeat(None, n_regs)))
    else:
        registers = {}
        for r_idx in reg_indices:
            registers[r_idx] = _Cell(None, False, True)
    if mem_specs:
        memory = {}
        for m_idx, m_len, m_mut in mem_specs:
            memory[m_idx] = list(map(_Cell, repeat(None, m_len), repeat(False, m_len), repeat(m_mut, m_len)))
    else:
        memory = {}
    frame = _Frame(function, registers, memory, register_types, memory_types)
    if len(param_regs) != len(arguments):
        raise ValueError("argument count mismatch")
    for p_reg, value in zip(param_regs, arguments):
        cell = registers[p_reg]
        cell.value = value
        cell.initialized = True
    block_name = "entry"
    idx = 0
    seg_start = 0
    block_insns = blocks[block_name]
    obs_batch = getattr(execution_observer, "instruction_batch", None) if execution_observer is not None else None
    obs_inst = None if obs_batch is not None else (execution_observer.instruction if execution_observer is not None else None)
    OP_CONST = IROpcode.CONST
    OP_MOVE = IROpcode.MOVE
    OP_JUMP = IROpcode.JUMP
    OP_BRANCH3 = IROpcode.BRANCH3
    OP_CALL = IROpcode.CALL
    OP_RETURN = IROpcode.RETURN
    OP_RELATE = IROpcode.RELATE
    OP_ADD = IROpcode.ADD
    OP_SUB = IROpcode.NUMERIC_DIFFERENCE
    OP_MUL = IROpcode.MULTIPLY
    OP_DIV = IROpcode.DIVIDE
    OP_COMPARE = IROpcode.COMPARE
    OP_LOAD = IROpcode.LOAD
    OP_STORE = IROpcode.STORE
    OP_ADDRESS_OF = IROpcode.ADDRESS_OF
    OP_REFERENCE_LOAD = IROpcode.REFERENCE_LOAD
    OP_REFERENCE_STORE = IROpcode.REFERENCE_STORE
    OP_CONST_STR = IROpcode.CONST_STR
    OP_INVERT = IROpcode.INVERT
    OP_CONVERT = IROpcode.CONVERT
    TYPE_I64 = IRType.I64
    TYPE_F64 = IRType.F64
    TYPE_TRIT = IRType.TRIT
    builtin_cache = _BUILTIN_NAME_CACHE
    i64_min = I64_MIN
    i64_max = I64_MAX
    if _limit_state is not None and _limit_state[3] is not None:
        obs_batch = None
        obs_inst = _make_limited_observer(_limit_state, execution_observer.instruction if execution_observer is not None else None)
    while True:
        if obs_inst is not None:
            obs_inst(function, block_name, idx)
        instruction = block_insns[idx]
        op = instruction.opcode
        if op is OP_CONST:
            cell = registers[instruction.result]
            cell.value = instruction.immediate
            cell.initialized = True
        elif op is OP_MOVE:
            src_cell = registers[instruction.operands[0]]
            if not src_cell.initialized:
                raise IRExecutionError(f"uninitialized register r{instruction.operands[0]}")
            res_reg = instruction.result
            val = src_cell.value
            if register_types[res_reg] is TYPE_I64 and type(val) is int and i64_min <= val <= i64_max:
                dst = registers[res_reg]
                dst.value = val
                dst.initialized = True
            else:
                _store_value(registers[res_reg], val, register_types[res_reg])
        elif op is OP_JUMP:
            if obs_batch is not None:
                obs_batch(function, idx - seg_start + 1)
                seg_start = 0
            block_name = instruction.targets[0]
            block_insns = blocks[block_name]
            idx = 0
            continue
        elif op is OP_BRANCH3:
            if obs_batch is not None:
                obs_batch(function, idx - seg_start + 1)
                seg_start = 0
            c0 = registers[instruction.operands[0]]
            if not c0.initialized:
                raise IRExecutionError(f"uninitialized register r{instruction.operands[0]}")
            value = c0.value
            if value == -1:
                block_name = instruction.targets[0]
            elif value == 0:
                block_name = instruction.targets[1]
            elif value == 1:
                block_name = instruction.targets[2]
            else:
                raise KeyError(value)
            block_insns = blocks[block_name]
            idx = 0
            continue
        elif op is OP_CALL:
            if obs_batch is not None:
                obs_batch(function, idx - seg_start + 1)
                seg_start = idx + 1
            arg_list = []
            for reg in instruction.operands:
                ac = registers[reg]
                if not ac.initialized:
                    raise IRExecutionError(f"uninitialized register r{reg}")
                arg_list.append(ac.value)
            args = tuple(arg_list)
            callee_name = instruction.callee or ""
            is_builtin = builtin_cache.get(callee_name)
            if is_builtin is None:
                is_builtin = (
                    callee_name in DYNAMIC_BUILTIN_SIGNATURES
                    or callee_name in BITWISE_INTRINSIC_SIGNATURES
                    or composite_vector_runtime_signature(callee_name) is not None
                )
                builtin_cache[callee_name] = is_builtin
            if is_builtin:
                result = _execute_dynamic_builtin(
                    callee_name,
                    args,
                    runtime=host_context.resources,
                )
            else:
                frame.block = block_name
                frame.index = idx
                callee = functions[callee_name]
                if _limit_state is not None:
                    next_depth = _limit_state[0] + 1
                    max_f = _limit_state[2]
                    if max_f is not None and next_depth > max_f:
                        raise IRExecutionError(
                            f"frame limit {max_f} exceeded in function '{callee.name}'"
                        )
                    _limit_state[0] = next_depth
                    try:
                        result = _execute_function(
                            functions,
                            callee,
                            args,
                            frame,
                            static_strings,
                            host_context,
                            execution_observer,
                            _fn_cache,
                            _limit_state,
                        )
                    finally:
                        _limit_state[0] -= 1
                else:
                    result = _execute_function(
                        functions,
                        callee,
                        args,
                        frame,
                        static_strings,
                        host_context,
                        execution_observer,
                        _fn_cache,
                        None,
                    )
            res_regs = instruction.results
            if res_regs:
                if len(res_regs) == 1:
                    r0 = res_regs[0]
                    if register_types[r0] is TYPE_I64 and type(result) is int and i64_min <= result <= i64_max:
                        dst = registers[r0]
                        dst.value = result
                        dst.initialized = True
                    else:
                        _store_value(registers[r0], result, register_types[r0])
                else:
                    values = result if isinstance(result, tuple) else (result,)
                    if len(values) != len(res_regs):
                        raise IRExecutionError("call result width does not match returned value width")
                    for register, value in zip(res_regs, values, strict=True):
                        if register_types[register] is TYPE_I64 and type(value) is int and i64_min <= value <= i64_max:
                            dst = registers[register]
                            dst.value = value
                            dst.initialized = True
                        else:
                            _store_value(registers[register], value, register_types[register])
        elif op is OP_RELATE:
            ops = instruction.operands
            c0 = registers[ops[0]]
            c1 = registers[ops[1]]
            if not c0.initialized:
                raise IRExecutionError(f"uninitialized register r{ops[0]}")
            if not c1.initialized:
                raise IRExecutionError(f"uninitialized register r{ops[1]}")
            left = c0.value
            right = c1.value
            relation = instruction.immediate
            if relation == 0:
                truth = left == right
            elif relation == 1:
                truth = left != right
            elif relation == 2:
                truth = left < right
            elif relation == 3:
                truth = left <= right
            elif relation == 4:
                truth = left > right
            elif relation == 5:
                truth = left >= right
            else:
                raise KeyError(relation)
            res_reg = instruction.result
            res_val = -1 if truth else 0
            if register_types[res_reg] is TYPE_TRIT:
                dst = registers[res_reg]
                dst.value = res_val
                dst.initialized = True
            else:
                _store_value(registers[res_reg], res_val, register_types[res_reg])
        elif op is OP_RETURN:
            if obs_batch is not None:
                obs_batch(function, idx - seg_start + 1)
            ops = instruction.operands
            if len(ops) == 1:
                rc = registers[ops[0]]
                if not rc.initialized:
                    raise IRExecutionError(f"uninitialized register r{ops[0]}")
                result = rc.value
            else:
                vals = []
                for register in ops:
                    rc = registers[register]
                    if not rc.initialized:
                        raise IRExecutionError(f"uninitialized register r{register}")
                    vals.append(rc.value)
                result = tuple(vals)
            if execution_observer is not None:
                execution_observer.function_return(caller, function, result)
            return result
        elif op in _ARITH_OPS:
            res_reg = instruction.result
            result_type = register_types[res_reg]
            ops = instruction.operands
            c0 = registers[ops[0]]
            c1 = registers[ops[1]]
            if not c0.initialized:
                raise IRExecutionError(f"uninitialized register r{ops[0]}")
            if not c1.initialized:
                raise IRExecutionError(f"uninitialized register r{ops[1]}")
            left = c0.value
            right = c1.value
            if result_type is TYPE_I64:
                if op is OP_ADD:
                    if type(left) is int and type(right) is int:
                        r = left + right
                        if i64_min <= r <= i64_max:
                            dst = registers[res_reg]
                            dst.value = r
                            dst.initialized = True
                            idx += 1
                            continue
                    result = checked_i64_add(left, right)
                elif op is OP_SUB:
                    if type(left) is int and type(right) is int:
                        r = left - right
                        if i64_min <= r <= i64_max:
                            dst = registers[res_reg]
                            dst.value = r
                            dst.initialized = True
                            idx += 1
                            continue
                    result = checked_i64_sub(left, right)
                elif op is OP_MUL:
                    result = checked_i64_mul(left, right)
                else:
                    result = checked_i64_div(left, right)
                dst = registers[res_reg]
                dst.value = result
                dst.initialized = True
                idx += 1
                continue
            elif result_type is TYPE_F64:
                if op is OP_ADD:
                    result = validate_f64(float(left) + float(right))
                elif op is OP_SUB:
                    result = validate_f64(float(left) - float(right))
                elif op is OP_MUL:
                    result = validate_f64(float(left) * float(right))
                else:
                    result = NumericValue.f64(float(left)).divide(NumericValue.f64(float(right))).value
            else:
                result = add(left, right, _width(result_type))
            _store_value(registers[res_reg], result, result_type)
        elif op is OP_COMPARE:
            ops = instruction.operands
            operand_type = register_types[ops[0]]
            left = _read(frame, ops[0])
            right = _read(frame, ops[1])
            if operand_type in _COMPARE_SCALAR_TYPES:
                result = -1 if left < right else 1 if left > right else 0
            else:
                result = compare(left, right, _width(operand_type))
            _store_value(registers[instruction.result], result, register_types[instruction.result])
        elif op is OP_LOAD:
            cell = _checked_memory_cell(
                memory[instruction.memory],
                _read(frame, instruction.operands[0]),
            )
            if not cell.initialized:
                raise IRExecutionError("uninitialized memory load")
            _store_value(registers[instruction.result], cell.value, register_types[instruction.result])
        elif op is OP_STORE:
            cell = _checked_memory_cell(
                memory[instruction.memory],
                _read(frame, instruction.operands[0]),
            )
            if not cell.mutable and cell.initialized and not instruction.initialization:
                raise IRExecutionError("immutable memory write")
            _store_value(cell, _read(frame, instruction.operands[1]), memory_types[instruction.memory])
        elif op is OP_ADDRESS_OF:
            if instruction.memory is not None:
                index = _read(frame, instruction.operands[0]) if instruction.operands else 0
                cells = memory[instruction.memory]
                if not isinstance(index, int) or not 0 <= index < len(cells):
                    raise IRExecutionError("array reference index is out of bounds")
                if instruction.reference_is_slice:
                    _store_value(
                        registers[instruction.result],
                        SliceValue(tuple(cells), index, len(cells) - index, instruction.reference_mutable),
                        register_types[instruction.result],
                    )
                    idx += 1
                    continue
                cell = cells[index]
            else:
                cell = registers[instruction.operands[0]]
            _store_value(
                registers[instruction.result],
                ReferenceValue(cell, 0, instruction.reference_mutable),
                register_types[instruction.result],
            )
        elif op is OP_REFERENCE_LOAD:
            ref = _read(frame, instruction.operands[0])
            if not isinstance(ref, ReferenceValue) or not ref.cell.initialized:
                raise IRExecutionError("invalid reference load")
            _store_value(registers[instruction.result], ref.cell.value, register_types[instruction.result])
        elif op is OP_REFERENCE_STORE:
            ref = _read(frame, instruction.operands[0])
            if not isinstance(ref, ReferenceValue) or not ref.mutable:
                raise IRExecutionError("shared reference store")
            _store_value(ref.cell, _read(frame, instruction.operands[1]), instruction.reference_target)
        elif op is OP_CONST_STR:
            cell = registers[instruction.result]
            cell.value = static_strings[instruction.static_string]
            cell.initialized = True
        elif op is OP_INVERT:
            result_type = register_types[instruction.result]
            value = _read(frame, instruction.operands[0])
            if result_type is TYPE_I64:
                result = checked_i64_neg(value)
            elif result_type is TYPE_F64:
                result = validate_f64(-float(value))
            else:
                result = invert(value, _width(result_type))
            _store_value(registers[instruction.result], result, result_type)
        elif op is OP_CONVERT:
            source_type = register_types[instruction.operands[0]]
            result_type = register_types[instruction.result]
            value = _read(frame, instruction.operands[0])
            if result_type is TYPE_I64:
                result = validate_i64(int(value))
            elif result_type is TYPE_F64:
                result = validate_f64(value)
            elif source_type is TYPE_I64 and result_type is IRType.TRYTE:
                result = checked_i64_to_tryte(value)
            else:
                raise IRExecutionError(f"unsupported conversion {source_type.value} -> {result_type.value}")
            _store_value(registers[instruction.result], result, result_type)
        elif op in _MINMAX_OPS:
            fn = tritwise_min if op is IROpcode.MINIMUM else tritwise_max
            _store_value(
                registers[instruction.result],
                fn(_read(frame, instruction.operands[0]), _read(frame, instruction.operands[1]), _width(register_types[instruction.result])),
                register_types[instruction.result],
            )
        elif op is IROpcode.AGGREGATE_ADDRESS_OF:
            if not instruction.reference_aggregate:
                raise IRExecutionError("aggregate reference is missing its type identity")
            if len(instruction.operands) != len(instruction.aggregate_field_paths):
                raise IRExecutionError("aggregate reference field layout is inconsistent")
            fields_list = []
            for path, register in zip(
                instruction.aggregate_field_paths,
                instruction.operands,
                strict=True,
            ):
                fields_list.append((path, registers[register]))
            fields = tuple(fields_list)
            _write(
                frame,
                instruction.result,
                AggregateReferenceValue(
                    instruction.reference_aggregate,
                    fields,
                    instruction.reference_mutable,
                ),
            )
        elif op is IROpcode.AGGREGATE_FIELD_LOAD:
            aggregate = _read(frame, instruction.operands[0])
            if not isinstance(aggregate, AggregateReferenceValue):
                raise IRExecutionError("invalid aggregate reference load")
            cell = aggregate.field(instruction.aggregate_field_path)
            if not cell.initialized:
                raise IRExecutionError("uninitialized aggregate field load")
            _write(frame, instruction.result, cell.value)
        elif op is IROpcode.AGGREGATE_FIELD_ADDRESS:
            aggregate = _read(frame, instruction.operands[0])
            if not isinstance(aggregate, AggregateReferenceValue):
                raise IRExecutionError("invalid aggregate reference address")
            cell = aggregate.field(instruction.aggregate_field_path)
            _write(
                frame,
                instruction.result,
                ReferenceValue(cell, 0, instruction.reference_mutable),
            )
        elif op is IROpcode.SLICE_LENGTH:
            value = _read(frame, instruction.operands[0])
            if not isinstance(value, SliceValue):
                raise IRExecutionError("invalid slice value")
            _write(frame, instruction.result, value.length)
        elif op is IROpcode.SLICE_LOAD:
            value = _read(frame, instruction.operands[0])
            index = _read(frame, instruction.operands[2])
            if not isinstance(value, SliceValue) or not isinstance(index, int) or not 0 <= index < value.length:
                raise IRExecutionError("slice index is out of bounds")
            cell = value.cells[value.offset + index]
            if not cell.initialized:
                raise IRExecutionError("uninitialized slice load")
            _write(frame, instruction.result, cell.value)
        elif op is IROpcode.SLICE_STORE:
            value = _read(frame, instruction.operands[0])
            index = _read(frame, instruction.operands[2])
            if not isinstance(value, SliceValue) or not value.mutable or not isinstance(index, int) or not 0 <= index < value.length:
                raise IRExecutionError("invalid mutable slice store")
            _store_value(value.cells[value.offset + index], _read(frame, instruction.operands[3]), instruction.reference_target)
        elif op is IROpcode.SLICE_NO_ALIAS:
            left = _read(frame, instruction.operands[0])
            left_len = _read(frame, instruction.operands[1])
            right = _read(frame, instruction.operands[2])
            right_len = _read(frame, instruction.operands[3])
            if not isinstance(left, SliceValue) or not isinstance(right, SliceValue):
                raise IRExecutionError("slice_no_alias requires slice values")
            if left.cells is not right.cells or left_len <= 0 or right_len <= 0:
                _write(frame, instruction.result, -1)
            else:
                disjoint = (left.offset + left_len <= right.offset) or (right.offset + right_len <= left.offset)
                _write(frame, instruction.result, -1 if disjoint else 0)
        elif op in _VEC_CPU_OPS:
            _write(frame, instruction.result, -1)
        elif op is IROpcode.VEC_ZEROUPPER:
            pass
        elif op in _VEC_LOAD_OPS:
            lanes = 2 if op is IROpcode.VEC_LOAD_F64X2 else 4
            value = _read(frame, instruction.operands[0])
            index = _read(frame, instruction.operands[2])
            if not isinstance(value, SliceValue) or not isinstance(index, int) or index < 0 or index + lanes - 1 >= value.length:
                raise IRExecutionError(f"{op.value} index is out of bounds")
            cells = [value.cells[value.offset + index + k] for k in range(lanes)]
            if any(not c.initialized for c in cells):
                raise IRExecutionError(f"uninitialized {op.value}")
            _write(frame, instruction.result, tuple(float(c.value) for c in cells))
        elif op in _VEC_STORE_OPS:
            lanes = 2 if op is IROpcode.VEC_STORE_F64X2 else 4
            value = _read(frame, instruction.operands[0])
            index = _read(frame, instruction.operands[2])
            vec = _read(frame, instruction.operands[3])
            if not isinstance(value, SliceValue) or not value.mutable or not isinstance(index, int) or index < 0 or index + lanes - 1 >= value.length:
                raise IRExecutionError(f"invalid {op.value}")
            for k in range(lanes):
                _store_value(value.cells[value.offset + index + k], float(vec[k]), TYPE_F64)
        elif op in _VEC_SPLAT_OPS:
            lanes = 2 if op is IROpcode.VEC_SPLAT_F64X2 else 4
            scalar = float(_read(frame, instruction.operands[0]))
            _write(frame, instruction.result, (scalar,) * lanes)
        elif op in _VEC_ADD_OPS:
            a = _read(frame, instruction.operands[0])
            b = _read(frame, instruction.operands[1])
            _write(frame, instruction.result, tuple(x + y for x, y in zip(a, b)))
        elif op in _VEC_SUB_OPS:
            a = _read(frame, instruction.operands[0])
            b = _read(frame, instruction.operands[1])
            _write(frame, instruction.result, tuple(x - y for x, y in zip(a, b)))
        elif op in _VEC_MUL_OPS:
            a = _read(frame, instruction.operands[0])
            b = _read(frame, instruction.operands[1])
            _write(frame, instruction.result, tuple(x * y for x, y in zip(a, b)))
        elif op in _VEC_DIV_OPS:
            a = _read(frame, instruction.operands[0])
            b = _read(frame, instruction.operands[1])
            try:
                _write(frame, instruction.result, tuple(x / y for x, y in zip(a, b)))
            except ZeroDivisionError as error:
                raise IRExecutionError("division by zero") from error
        elif op is IROpcode.VEC_FMA_F64X4:
            a = _read(frame, instruction.operands[0])
            b = _read(frame, instruction.operands[1])
            c = _read(frame, instruction.operands[2])
            _write(
                frame,
                instruction.result,
                (
                    _ieee754_fma(a[0], b[0], c[0]),
                    _ieee754_fma(a[1], b[1], c[1]),
                    _ieee754_fma(a[2], b[2], c[2]),
                    _ieee754_fma(a[3], b[3], c[3]),
                ),
            )
        elif op is IROpcode.VEC_REDUCE_ADD_F64X2:
            vec = _read(frame, instruction.operands[0])
            _write(frame, instruction.result, vec[0] + vec[1])
        elif op is IROpcode.VEC_REDUCE_ADD_F64X4:
            vec = _read(frame, instruction.operands[0])
            _write(frame, instruction.result, (vec[0] + vec[2]) + (vec[1] + vec[3]))
        elif op in _VEC_ORDERED_ADD_OPS:
            acc = float(_read(frame, instruction.operands[0]))
            vec = _read(frame, instruction.operands[1])
            for v in vec:
                acc = acc + v
            _write(frame, instruction.result, acc)
        else:
            raise IRExecutionError(f"unsupported IR opcode {op}")
        idx += 1


def _ieee754_fma(a: float, b: float, c: float) -> float:
    """Compute IEEE-754 single-rounded fused multiply-add (a * b + c)."""
    fn = getattr(math, "fma", None)
    if fn is not None:
        return fn(a, b, c)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    exact = Fraction.from_float(a) * Fraction.from_float(b) + Fraction.from_float(c)
    if exact == 0:
        return -0.0 if (math.copysign(1.0, a) * math.copysign(1.0, b) < 0 and math.copysign(1.0, c) < 0 and c == 0.0) else 0.0
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def _register_type(function, register):
    return next(item.type for item in function.registers if item.index == register)


def _read(frame, register):
    cell = frame.registers[register]
    if not cell.initialized: raise IRExecutionError(f"uninitialized register r{register}")
    return cell.value


def _write(frame, register, value):
    cell = frame.registers[register]
    _store_value(cell, value, frame.register_types[register])


def _memory_type(function, memory_index):
    return next(item.element_type for item in function.memory_objects if item.index == memory_index)


def _checked_memory_cell(cells, index):
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
        or index >= len(cells)
    ):
        raise IRExecutionError("memory index is out of bounds")
    return cells[index]


def _store_value(cell, value, value_type):
    if value_type is IRType.REFERENCE:
        if not isinstance(value, (ReferenceValue, SliceValue, AggregateReferenceValue)):
            raise IRExecutionError("invalid null or non-provenance reference")
    elif value_type is IRType.STRING:
        if not isinstance(value, str):
            raise IRExecutionError("invalid string value")
    elif value_type is IRType.BYTES:
        if not isinstance(value, DynamicBytes):
            raise IRExecutionError("invalid bytes value")
    elif value_type is IRType.TEXT:
        if not isinstance(value, DynamicText):
            raise IRExecutionError("invalid text value")
    elif value_type is IRType.VECTOR:
        if not isinstance(value, (DynamicVector, DynamicCompositeVector, DynamicMap, DynamicTextMap, DynamicSet)):
            raise IRExecutionError("invalid vector value")
    elif value_type is IRType.I64:
        try:
            validate_i64(value)
        except (TypeError, ValueError) as error:
            raise IRExecutionError(f"invalid i64 value: {value!r}") from error
    elif value_type is IRType.F64:
        try:
            validate_f64(value)
        except (TypeError, ValueError) as error:
            raise IRExecutionError(f"invalid f64 value: {value!r}") from error
    elif value_type in _F64_VEC_TYPES:
        expected_len = 2 if value_type is IRType.F64X2 else 4
        if not isinstance(value, tuple) or len(value) != expected_len:
            raise IRExecutionError(f"invalid {value_type.value} value: {value!r}")
        try:
            for lane in value:
                validate_f64(lane)
        except (TypeError, ValueError) as error:
            raise IRExecutionError(f"invalid {value_type.value} value: {value!r}") from error
    else:
        try:
            validate(value, _width(value_type))
        except (TernaryRangeError, TypeError, ValueError) as error:
            raise IRExecutionError(f"invalid {value_type.value} value: {value!r}") from error
    cell.value = value
    cell.initialized = True


def _reference_owner(value):
    if not isinstance(value, ReferenceValue) or not value.cell.initialized:
        raise IRExecutionError("invalid dynamic buffer reference")
    return value.cell.value


def _as_signed_i64(value: int) -> int:
    masked = value & 0xFFFFFFFFFFFFFFFF
    return masked - 0x10000000000000000 if (masked & 0x8000000000000000) else masked


def _execute_dynamic_builtin(
    name: str,
    args: tuple[object, ...],
    *,
    runtime: SourceResourceRuntime,
) -> object:
    if name.startswith("__s3_composite_vector__"):
        return _execute_composite_vector_builtin(name, args)
    if name == "bytes_get":
        return _reference_owner(args[0]).get(args[1])
    if name == "bytes_len":
        return _reference_owner(args[0]).length
    if name == "bytes_set":
        _reference_owner(args[0]).set(args[1], args[2])
        return 0
    if name == "bytes_push":
        _reference_owner(args[0]).push(args[1])
        return 0
    if name.startswith("i64_vector_"):
        return _execute_vector_builtin(name, args, "i64", i64_vector_new)
    resource_context = runtime
    if name == "i64_and":
        return _as_signed_i64(int(args[0]) & int(args[1]))
    if name == "i64_or":
        return _as_signed_i64((int(args[0]) & 0xFFFFFFFFFFFFFFFF) | (int(args[1]) & 0xFFFFFFFFFFFFFFFF))
    if name == "i64_xor":
        return _as_signed_i64((int(args[0]) & 0xFFFFFFFFFFFFFFFF) ^ (int(args[1]) & 0xFFFFFFFFFFFFFFFF))
    if name == "i64_not":
        return _as_signed_i64(~(int(args[0]) & 0xFFFFFFFFFFFFFFFF))
    if name == "i64_shl":
        shift = int(args[1])
        return 0 if shift < 0 or shift >= 64 else _as_signed_i64((int(args[0]) & 0xFFFFFFFFFFFFFFFF) << shift)
    if name == "i64_shr":
        shift = int(args[1])
        return 0 if shift < 0 or shift >= 64 else _as_signed_i64((int(args[0]) & 0xFFFFFFFFFFFFFFFF) >> shift)
    if name == "i64_ctz":
        u = int(args[0]) & 0xFFFFFFFFFFFFFFFF
        return 64 if u == 0 else (u & -u).bit_length() - 1
    if name == "f64_trunc_i64":
        return checked_f64_trunc_i64(args[0])
    if name == "f64_abs":
        return f64_abs(args[0])
    if name == "f64_min":
        return f64_min(args[0], args[1])
    if name == "f64_max":
        return f64_max(args[0], args[1])
    if name == "f64_copysign":
        return f64_copysign(args[0], args[1])
    if name == "sqrt":
        return sqrt_f64(args[0])
    if name == "host_capability_grant":
        return resource_context.grant(args[0])
    if name == "resource_open":
        return resource_context.open(args[0])
    if name == "resource_is_open":
        return resource_context.is_open(_reference_owner(args[0]))
    if name == "resource_kind":
        return resource_context.kind(_reference_owner(args[0]))
    if name == "resource_invoke":
        return resource_context.invoke(_reference_owner(args[0]), args[1])
    if name == "resource_close":
        reference = args[0]
        handle = _reference_owner(reference)
        resource_context.close(handle)
        reference.cell.value = 0
        return 0
    if name == "bytes_new":
        return bytes_new(args[0])
    if name == "bytes_len":
        return _reference_owner(args[0]).length
    if name == "bytes_capacity":
        return _reference_owner(args[0]).capacity
    if name == "bytes_get":
        return _reference_owner(args[0]).get(args[1])
    if name == "bytes_set":
        _reference_owner(args[0]).set(args[1], args[2])
        return 0
    if name == "bytes_push":
        _reference_owner(args[0]).push(args[1])
        return 0
    if name == "bytes_reserve":
        _reference_owner(args[0]).reserve(args[1])
        return 0
    if name == "bytes_clone":
        return _reference_owner(args[0]).clone()
    if name == "bytes_concat":
        return _reference_owner(args[0]).concat(_reference_owner(args[1]))
    if name == "bytes_slice":
        return _reference_owner(args[0]).slice(args[1], args[2])
    if name == "bytes_from_text":
        return bytes_from_text(_reference_owner(args[0]))
    if name == "text_new":
        return text_new(args[0])
    if name == "text_from_static":
        return DynamicText.from_static(args[0])
    if name == "text_len":
        return _reference_owner(args[0]).length
    if name == "text_capacity":
        return _reference_owner(args[0]).capacity
    if name == "text_reserve":
        _reference_owner(args[0]).reserve(args[1])
        return 0
    if name == "text_append":
        _reference_owner(args[0]).append(_reference_owner(args[1]))
        return 0
    if name == "text_append_static":
        _reference_owner(args[0]).append_static(args[1])
        return 0
    if name == "text_clone":
        return _reference_owner(args[0]).clone()
    if name == "text_concat":
        return _reference_owner(args[0]).concat(_reference_owner(args[1]))
    if name == "text_slice":
        return _reference_owner(args[0]).slice(args[1], args[2])
    if name == "text_find":
        return _reference_owner(args[0]).find(_reference_owner(args[1]))
    if name == "text_from_bytes":
        return text_from_bytes(_reference_owner(args[0]))
    if name.startswith("tryte_vector_"):
        return _execute_vector_builtin(name, args, "tryte", tryte_vector_new)
    if name.startswith("i64_vector_"):
        return _execute_vector_builtin(name, args, "i64", i64_vector_new)
    if name == "f64_vector_dot":
        left = _reference_owner(args[0])
        right = _reference_owner(args[1])
        if not isinstance(left, DynamicVector) or left.element_type != "f64":
            raise IRExecutionError("invalid f64 vector reference")
        if not isinstance(right, DynamicVector) or right.element_type != "f64":
            raise IRExecutionError("invalid f64 vector reference")
        if left.length != right.length:
            raise IRExecutionError("vector lengths must match")
        return sum(left.get(i) * right.get(i) for i in range(left.length))
    if name == "f64_vector_axpy":
        alpha = float(args[0])
        vx = _reference_owner(args[1])
        vy = _reference_owner(args[2])
        if not isinstance(vx, DynamicVector) or vx.element_type != "f64":
            raise IRExecutionError("invalid f64 vector reference")
        if not isinstance(vy, DynamicVector) or vy.element_type != "f64":
            raise IRExecutionError("invalid f64 vector reference")
        if vx.length != vy.length:
            raise IRExecutionError("vector lengths must match")
        for i in range(vx.length):
            vy.set(i, alpha * vx.get(i) + vy.get(i))
        return 0
    if name.startswith("f64_vector_"):
        return _execute_vector_builtin(name, args, "f64", f64_vector_new)
    if name.startswith("__s3_composite_vector__"):
        return _execute_composite_vector_builtin(name, args)
    if name.startswith("i64_map_") or name.startswith("text_i64_map_"):
        return _execute_map_builtin(name, args)
    if name.startswith("i64_set_"):
        return _execute_set_builtin(name, args)
    raise IRExecutionError(f"unsupported dynamic builtin '{name}'")


def _execute_composite_vector_builtin(name: str, args: tuple[object, ...]) -> object:
    spec = _COMPOSITE_VEC_SPEC_CACHE.get(name)
    if spec is None:
        prefix = "__s3_composite_vector__"
        if composite_vector_runtime_signature(name) is None:
            raise IRExecutionError("malformed composite vector builtin")
        parts = name[len(prefix) :].split("__")
        if len(parts) != 3:
            raise IRExecutionError("malformed composite vector builtin")
        encoded_type, encoded_cells, operation = parts
        element_types = tuple(encoded_cells.split("-")) if encoded_cells != "empty" else ()
        spec = (encoded_type, element_types, operation, len(element_types))
        _COMPOSITE_VEC_SPEC_CACHE[name] = spec
    encoded_type, element_types, operation, width = spec
    if operation == "get":
        owner = _reference_owner(args[0])
        if not isinstance(owner, DynamicCompositeVector):
            raise IRExecutionError("invalid composite vector reference")
        value = owner.get(args[1])
        return value[0] if width == 1 else value
    if operation == "len":
        owner = _reference_owner(args[0])
        if not isinstance(owner, DynamicCompositeVector):
            raise IRExecutionError("invalid composite vector reference")
        return owner.length
    if operation == "new":
        return DynamicCompositeVector(encoded_type, element_types, args[0])
    owner = _reference_owner(args[0])
    if not isinstance(owner, DynamicCompositeVector):
        raise IRExecutionError("invalid composite vector reference")
    if operation == "capacity":
        return owner.capacity
    if operation == "reserve":
        owner.reserve(args[1])
        return 0
    if operation == "push":
        owner.push(args[1 : 1 + width])
        return 0
    if operation == "pop":
        value = owner.pop()
        return value[0] if width == 1 else value
    if operation == "set":
        owner.set(args[1], args[2 : 2 + width])
        return 0
    if operation == "clone":
        return owner.clone()
    if operation == "slice":
        return owner.slice(args[1], args[2])
    raise IRExecutionError(f"unsupported composite vector operation '{operation}'")


def _execute_vector_builtin(name: str, args: tuple[object, ...], element_type: str, constructor) -> object:
    operation = name[len(element_type) + len("_vector_") :]
    if operation == "new":
        return constructor(args[0])
    owner = _reference_owner(args[0])
    if not isinstance(owner, DynamicVector) or owner.element_type != element_type:
        raise IRExecutionError(f"invalid {element_type} vector reference")
    if operation == "len":
        return owner.length
    if operation == "capacity":
        return owner.capacity
    if operation == "reserve":
        owner.reserve(args[1])
        return 0
    if operation == "push":
        owner.push(args[1])
        return 0
    if operation == "pop":
        return owner.pop()
    if operation == "get":
        return owner.get(args[1])
    if operation == "set":
        owner.set(args[1], args[2])
        return 0
    if operation == "clone":
        return owner.clone()
    if operation == "slice":
        return owner.slice(args[1], args[2])
    raise IRExecutionError(f"unsupported vector builtin '{name}'")


def _execute_map_builtin(name: str, args: tuple[object, ...]) -> object:
    from .dynamic import i64_map_new, text_i64_map_new

    if name == "i64_map_new":
        return i64_map_new(args[0])
    if name == "text_i64_map_new":
        return text_i64_map_new(args[0])
    owner = _reference_owner(args[0])
    is_text_map = name.startswith("text_i64_map_")
    if is_text_map:
        from .dynamic import DynamicTextMap
        if not isinstance(owner, DynamicTextMap):
            raise IRExecutionError("invalid text,i64 map reference")
        prefix = "text_i64_map_"
    else:
        if not isinstance(owner, DynamicMap):
            raise IRExecutionError("invalid i64 map reference")
        prefix = "i64_map_"
    operation = name[len(prefix) :]
    if operation == "len":
        return owner.length
    if operation == "capacity":
        return owner.capacity
    if operation == "reserve":
        owner.reserve(args[1])
        return 0
    if operation == "put":
        owner.put(_reference_owner(args[1]) if is_text_map else args[1], args[2])
        return 0
    if operation == "contains":
        return owner.contains(_reference_owner(args[1]) if is_text_map else args[1])
    if operation == "get":
        return owner.get(_reference_owner(args[1]) if is_text_map else args[1])
    if operation == "remove":
        owner.remove(_reference_owner(args[1]) if is_text_map else args[1])
        return 0
    if operation == "key_at":
        return owner.key_at(args[1])
    if operation == "value_at":
        return owner.value_at(args[1])
    if operation == "clone":
        return owner.clone()
    raise IRExecutionError(f"unsupported map builtin '{name}'")


def _execute_set_builtin(name: str, args: tuple[object, ...]) -> object:
    from .dynamic import i64_set_new

    if name == "i64_set_new":
        return i64_set_new(args[0])
    owner = _reference_owner(args[0])
    if not isinstance(owner, DynamicSet):
        raise IRExecutionError("invalid i64 set reference")
    operation = name[len("i64_set_") :]
    if operation == "len":
        return owner.length
    if operation == "capacity":
        return owner.capacity
    if operation == "reserve":
        owner.reserve(args[1])
        return 0
    if operation == "add":
        owner.add(args[1])
        return 0
    if operation == "contains":
        return owner.contains(args[1])
    if operation == "remove":
        owner.remove(args[1])
        return 0
    if operation == "at":
        return owner.at(args[1])
    if operation == "clone":
        return owner.clone()
    raise IRExecutionError(f"unsupported set builtin '{name}'")
