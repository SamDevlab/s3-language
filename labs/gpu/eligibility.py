from __future__ import annotations

from dataclasses import dataclass

from bootstrap.s3 import ast
from bootstrap.s3.semantic import SemanticModel


class GpuEligibilityError(ValueError):
    """Raised when an S3 function is not eligible for GPU lowering."""


@dataclass(frozen=True)
class GpuEligibilityReport:
    eligible: bool
    function_name: str
    reason: str
    narrowing_contract: str | None
    slice_params: tuple[tuple[str, str, bool], ...]  # (name, wgsl_elem_type, mutable)
    scalar_params: tuple[tuple[str, str], ...]  # (name, wgsl_type)


def _map_scalar_type(type_name: ast.DeclaredType, allow_narrowing: bool) -> str:
    if type_name is ast.TypeName.I64:
        if not allow_narrowing:
            raise GpuEligibilityError(
                "i64 parameter/local requires explicit allow_narrowing=True contract (i64 -> i32)"
            )
        return "i32"
    if type_name is ast.TypeName.F64:
        if not allow_narrowing:
            raise GpuEligibilityError(
                "f64 parameter/local requires explicit allow_narrowing=True contract (f64 -> f32, tol=1e-5)"
            )
        return "f32"
    if type_name in {ast.TypeName.TRIT, ast.TypeName.TRYTE}:
        raise GpuEligibilityError(
            f"ternary type '{type_name.value}' is not supported on GPU V1 (use CPU fallback)"
        )
    raise GpuEligibilityError(f"unsupported GPU type: {type_name!r}")


def _check_expr(expr: ast.Expression, fn_name: str) -> None:
    if isinstance(expr, (ast.IntegerLiteral, ast.FloatLiteral, ast.Identifier)):
        return
    if isinstance(expr, ast.UnaryExpression):
        if expr.operator is ast.UnaryOperator.INVERT:
            raise GpuEligibilityError("ternary invert '~' is not supported on GPU")
        _check_expr(expr.operand, fn_name)
        return
    if isinstance(expr, ast.BinaryExpression):
        _check_expr(expr.left, fn_name)
        _check_expr(expr.right, fn_name)
        return
    if isinstance(expr, ast.IndexExpression):
        _check_expr(expr.target, fn_name)
        _check_expr(expr.index, fn_name)
        return
    if isinstance(expr, ast.CallExpression):
        callee = expr.callee.name if isinstance(expr.callee, ast.Identifier) else str(expr.callee)
        if callee == fn_name:
            raise GpuEligibilityError(f"recursion in '{fn_name}' is not supported on GPU")
        raise GpuEligibilityError(f"external/function call '{callee}' is not supported in GPU kernel V1")
    raise GpuEligibilityError(f"unsupported expression in GPU kernel: {type(expr).__name__}")


def _check_block(block: ast.Block, fn_name: str, allow_narrowing: bool) -> None:
    for stmt in block.statements:
        if isinstance(stmt, ast.VariableDeclaration):
            _map_scalar_type(stmt.type_name, allow_narrowing)
            if isinstance(stmt.initializer, ast.ArrayLiteral):
                raise GpuEligibilityError("array literals are not supported in GPU kernel V1")
            _check_expr(stmt.initializer, fn_name)
        elif isinstance(stmt, ast.AssignmentStatement):
            if isinstance(stmt.target, ast.IndexTarget):
                _check_expr(stmt.target.index, fn_name)
            elif not isinstance(stmt.target, ast.VariableTarget):
                raise GpuEligibilityError(f"unsupported assignment target: {type(stmt.target).__name__}")
            if isinstance(stmt.value, ast.ArrayLiteral):
                raise GpuEligibilityError("array literals are not supported in GPU kernel V1")
            _check_expr(stmt.value, fn_name)
        elif isinstance(stmt, ast.CompoundAssignmentStatement):
            if isinstance(stmt.target, ast.IndexTarget):
                _check_expr(stmt.target.index, fn_name)
            elif not isinstance(stmt.target, ast.VariableTarget):
                raise GpuEligibilityError(f"unsupported compound target: {type(stmt.target).__name__}")
            if isinstance(stmt.value, ast.ArrayLiteral):
                raise GpuEligibilityError("array literals are not supported in GPU kernel V1")
            _check_expr(stmt.value, fn_name)
        elif isinstance(stmt, ast.WhileStatement):
            _check_expr(stmt.condition, fn_name)
            _check_block(stmt.body, fn_name, allow_narrowing)
        elif isinstance(stmt, ast.ForStatement):
            _check_expr(stmt.start_expression, fn_name)
            _check_expr(stmt.end_expression, fn_name)
            _check_expr(stmt.step_expression, fn_name)
            _check_block(stmt.body, fn_name, allow_narrowing)
        elif isinstance(stmt, ast.SwitchStatement):
            _check_expr(stmt.expression, fn_name)
            for case in stmt.cases:
                _check_block(case.body, fn_name, allow_narrowing)
        elif isinstance(stmt, ast.ReturnStatement):
            _check_expr(stmt.expression, fn_name)
        elif isinstance(stmt, (ast.BreakStatement, ast.ContinueStatement)):
            continue
        else:
            raise GpuEligibilityError(f"unsupported statement in GPU kernel: {type(stmt).__name__}")


def analyze_gpu_eligibility(
    function: ast.FunctionDeclaration,
    semantic_model: SemanticModel | None = None,
    *,
    allow_narrowing: bool = False,
) -> GpuEligibilityReport:
    """Validate whether an S3 function can be lowered safely to a WGSL compute kernel."""
    del semantic_model
    slice_params: list[tuple[str, str, bool]] = []
    scalar_params: list[tuple[str, str]] = []
    has_mutable_slice = False

    try:
        if function.signature.type_parameters:
            raise GpuEligibilityError("generic functions are not supported on GPU V1")
        for param in function.parameters:
            if isinstance(param.type_name, ast.SliceType):
                wgsl_elem = _map_scalar_type(param.type_name.element_type, allow_narrowing)
                slice_params.append((param.name, wgsl_elem, param.type_name.mutable))
                if param.type_name.mutable:
                    has_mutable_slice = True
            else:
                wgsl_scalar = _map_scalar_type(param.type_name, allow_narrowing)
                scalar_params.append((param.name, wgsl_scalar))
        if not has_mutable_slice:
            raise GpuEligibilityError("GPU kernel requires at least one '&mut [...]' output slice parameter")
        _check_block(function.body, function.name, allow_narrowing)
    except GpuEligibilityError as exc:
        return GpuEligibilityReport(
            eligible=False,
            function_name=function.name,
            reason=str(exc),
            narrowing_contract=None,
            slice_params=tuple(slice_params),
            scalar_params=tuple(scalar_params),
        )

    contract = "explicit_f64_to_f32_and_i64_to_i32_tol_1e-5" if allow_narrowing else "exact_32bit"
    return GpuEligibilityReport(
        eligible=True,
        function_name=function.name,
        reason="eligible",
        narrowing_contract=contract,
        slice_params=tuple(slice_params),
        scalar_params=tuple(scalar_params),
    )
