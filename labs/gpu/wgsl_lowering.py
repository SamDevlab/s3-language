from __future__ import annotations

import hashlib
from dataclasses import dataclass

from bootstrap.s3 import ast
from bootstrap.s3.async_language import parse_async_language_source
from bootstrap.s3.compilation_context import SyntaxMode
from bootstrap.s3.parser import parse_tokens
from bootstrap.s3.semantic import analyze
from labs.gpu.eligibility import GpuEligibilityError, analyze_gpu_eligibility

_GID_PARAMS = {"gid_x": "i32(gid.x)", "gid_y": "i32(gid.y)", "gid_z": "i32(gid.z)"}

_CMP_OPS = {
    ast.BinaryOperator.LESS: "<",
    ast.BinaryOperator.LESS_EQUAL: "<=",
    ast.BinaryOperator.GREATER: ">",
    ast.BinaryOperator.GREATER_EQUAL: ">=",
    ast.BinaryOperator.EQUAL: "==",
    ast.BinaryOperator.NOT_EQUAL: "!=",
}

_ARITH_OPS = {
    ast.BinaryOperator.ADD: "+",
    ast.BinaryOperator.SUBTRACT: "-",
    ast.BinaryOperator.MULTIPLY: "*",
    ast.BinaryOperator.DIVIDE: "/",
}


@dataclass(frozen=True)
class GpuBindingSpec:
    binding: int
    name: str
    kind: str  # "storage_ro", "storage_rw", "uniform"
    wgsl_type: str


@dataclass(frozen=True)
class GpuUniformField:
    name: str
    wgsl_type: str  # "i32" or "f32"


@dataclass(frozen=True)
class CompiledGpuKernel:
    function_name: str
    wgsl_source: str
    s3_source_hash: str
    gpu_kernel_hash: str
    bindings: tuple[GpuBindingSpec, ...]
    uniform_fields: tuple[GpuUniformField, ...]
    workgroup_size: tuple[int, int, int]
    narrowing_contract: str


class _WgslEmitter:
    def __init__(self, uniform_names: set[str]) -> None:
        self._uniform_names = uniform_names
        self._sw_counter = 0

    def emit_expr(self, expr: ast.Expression, *, as_bool: bool = False) -> str:
        if isinstance(expr, ast.IntegerLiteral):
            return f"i32({expr.value})"
        if isinstance(expr, ast.FloatLiteral):
            return f"f32({expr.value!r})"
        if isinstance(expr, ast.Identifier):
            name = f"params.{expr.name}" if expr.name in self._uniform_names else expr.name
            return f"({name} != 0i)" if as_bool else name
        if isinstance(expr, ast.UnaryExpression):
            inner = self.emit_expr(expr.operand)
            if expr.operator is ast.UnaryOperator.NEGATE:
                return f"(-{inner})"
            raise GpuEligibilityError(f"unsupported unary op: {expr.operator}")
        if isinstance(expr, ast.IndexExpression):
            if not isinstance(expr.target, ast.Identifier):
                raise GpuEligibilityError("index target must be a slice identifier")
            idx = self.emit_expr(expr.index)
            return f"{expr.target.name}[u32({idx})]"
        if isinstance(expr, ast.BinaryExpression):
            lhs = self.emit_expr(expr.left)
            rhs = self.emit_expr(expr.right)
            if expr.operator in _ARITH_OPS:
                return f"({lhs} {_ARITH_OPS[expr.operator]} {rhs})"
            if expr.operator is ast.BinaryOperator.MINIMUM:
                return f"min({lhs}, {rhs})"
            if expr.operator is ast.BinaryOperator.MAXIMUM:
                return f"max({lhs}, {rhs})"
            if expr.operator in _CMP_OPS:
                cmp_str = f"({lhs} {_CMP_OPS[expr.operator]} {rhs})"
                return cmp_str if as_bool else f"select(0i, -1i, {cmp_str})"
            if expr.operator is ast.BinaryOperator.COMPARE:
                return f"select(select(0i, 1i, ({lhs} > {rhs})), -1i, ({lhs} < {rhs}))"
        raise GpuEligibilityError(f"unsupported expression: {type(expr).__name__}")

    def emit_block(self, block: ast.Block, indent: str = "    ") -> list[str]:
        lines: list[str] = []
        for stmt in block.statements:
            if isinstance(stmt, ast.VariableDeclaration):
                wtype = "i32" if stmt.type_name is ast.TypeName.I64 else "f32"
                assert not isinstance(stmt.initializer, ast.ArrayLiteral)
                init_expr = self.emit_expr(stmt.initializer)
                kw = "var" if stmt.mutable else "let"
                lines.append(f"{indent}{kw} {stmt.name}: {wtype} = {init_expr};")
            elif isinstance(stmt, ast.AssignmentStatement):
                assert not isinstance(stmt.value, ast.ArrayLiteral)
                rhs = self.emit_expr(stmt.value)
                if isinstance(stmt.target, ast.VariableTarget):
                    lines.append(f"{indent}{stmt.target.name} = {rhs};")
                elif isinstance(stmt.target, ast.IndexTarget):
                    idx = self.emit_expr(stmt.target.index)
                    lines.append(f"{indent}{stmt.target.array_name}[u32({idx})] = {rhs};")
            elif isinstance(stmt, ast.CompoundAssignmentStatement):
                assert not isinstance(stmt.value, ast.ArrayLiteral)
                rhs = self.emit_expr(stmt.value)
                op = _ARITH_OPS[stmt.operator]
                if isinstance(stmt.target, ast.VariableTarget):
                    lines.append(f"{indent}{stmt.target.name} {op}= {rhs};")
                elif isinstance(stmt.target, ast.IndexTarget):
                    idx = self.emit_expr(stmt.target.index)
                    lines.append(f"{indent}{stmt.target.array_name}[u32({idx})] {op}= {rhs};")
            elif isinstance(stmt, ast.WhileStatement):
                cond = self.emit_expr(stmt.condition, as_bool=True)
                lines.append(f"{indent}while ({cond}) {{")
                lines.extend(self.emit_block(stmt.body, indent + "    "))
                lines.append(f"{indent}}}")
            elif isinstance(stmt, ast.ForStatement):
                start = self.emit_expr(stmt.start_expression)
                end = self.emit_expr(stmt.end_expression)
                step = self.emit_expr(stmt.step_expression)
                v = stmt.variable_name
                lines.append(f"{indent}for (var {v}: i32 = {start}; {v} < {end}; {v} += {step}) {{")
                lines.extend(self.emit_block(stmt.body, indent + "    "))
                lines.append(f"{indent}}}")
            elif isinstance(stmt, ast.SwitchStatement):
                sw = f"_sw_{self._sw_counter}"
                self._sw_counter += 1
                expr_s = self.emit_expr(stmt.expression)
                lines.append(f"{indent}let {sw}: i32 = {expr_s};")
                first = True
                for case in stmt.cases:
                    if case.label is None:
                        lines.append(f"{indent}else {{")
                    else:
                        if not isinstance(case.label, int):
                            raise GpuEligibilityError("only integer/ternary switch cases are supported on GPU")
                        kw = "if" if first else "else if"
                        first = False
                        lines.append(f"{indent}{kw} ({sw} == i32({case.label})) {{")
                    lines.extend(self.emit_block(case.body, indent + "    "))
                    lines.append(f"{indent}}}")
            elif isinstance(stmt, ast.ReturnStatement):
                lines.append(f"{indent}return;")
            elif isinstance(stmt, ast.BreakStatement):
                lines.append(f"{indent}break;")
            elif isinstance(stmt, ast.ContinueStatement):
                lines.append(f"{indent}continue;")
        return lines


def compile_s3_to_wgsl(
    source: str,
    function_name: str,
    *,
    allow_narrowing: bool = False,
    workgroup_size: tuple[int, int, int] = (64, 1, 1),
) -> CompiledGpuKernel:
    """Compile an eligible S3 function from source AST+semantics directly to a WGSL compute shader."""
    parsed = parse_async_language_source(source, mode=SyntaxMode.V0_6)
    program = parse_tokens(parsed.tokens, mode=SyntaxMode.V0_6)
    semantic_model = analyze(program)
    fn = next((f for f in program.functions if f.name == function_name), None)
    if fn is None:
        raise GpuEligibilityError(f"function '{function_name}' not found in S3 source")

    report = analyze_gpu_eligibility(fn, semantic_model, allow_narrowing=allow_narrowing)
    if not report.eligible:
        raise GpuEligibilityError(report.reason)

    bindings: list[GpuBindingSpec] = []
    header_lines: list[str] = []
    binding_idx = 0

    for name, wgsl_elem, mutable in report.slice_params:
        access = "read_write" if mutable else "read"
        kind = "storage_rw" if mutable else "storage_ro"
        bindings.append(GpuBindingSpec(binding_idx, name, kind, f"array<{wgsl_elem}>"))
        header_lines.append(
            f"@group(0) @binding({binding_idx}) var<storage, {access}> {name}: array<{wgsl_elem}>;"
        )
        binding_idx += 1

    uniform_fields: list[GpuUniformField] = []
    gid_bindings: list[str] = []
    for name, wgsl_type in report.scalar_params:
        if name in _GID_PARAMS:
            gid_bindings.append(f"    let {name}: i32 = {_GID_PARAMS[name]};")
        else:
            uniform_fields.append(GpuUniformField(name, wgsl_type))

    uniform_names = {uf.name for uf in uniform_fields}
    if uniform_fields:
        header_lines.append("struct S3Params {")
        for uf in uniform_fields:
            header_lines.append(f"    {uf.name}: {uf.wgsl_type},")
        header_lines.append("};")
        header_lines.append(f"@group(0) @binding({binding_idx}) var<uniform> params: S3Params;")
        bindings.append(GpuBindingSpec(binding_idx, "params", "uniform", "S3Params"))

    wx, wy, wz = workgroup_size
    emitter = _WgslEmitter(uniform_names)
    body_lines = emitter.emit_block(fn.body, indent="    ")

    wgsl_parts = [
        *header_lines,
        "",
        f"@compute @workgroup_size({wx}, {wy}, {wz})",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {",
        *gid_bindings,
        *body_lines,
        "}",
        "",
    ]
    wgsl_source = "\n".join(wgsl_parts)
    s3_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    gpu_hash = hashlib.sha256(wgsl_source.encode("utf-8")).hexdigest()
    return CompiledGpuKernel(
        function_name=function_name,
        wgsl_source=wgsl_source,
        s3_source_hash=s3_hash,
        gpu_kernel_hash=gpu_hash,
        bindings=tuple(bindings),
        uniform_fields=tuple(uniform_fields),
        workgroup_size=workgroup_size,
        narrowing_contract=report.narrowing_contract or "exact_32bit",
    )
