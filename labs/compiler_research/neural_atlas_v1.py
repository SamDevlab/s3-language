"""Host adapter and iterative workspace engine for S3 ATLAS-RNM (s3.v1.neural_atlas_v1).

Executes differentiable relational + content-salience pointer attention and
learned value transformations inside compiled S3 (either S3 Reference IR or
Linux x86-64 Native shared-library FFI). Every operation explicitly declares
its execution backend.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import platform
import tempfile
from typing import Any, Sequence

from bootstrap.s3.ffi import build_shared_library_from_compilation
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_sources
from .stdlib import standard_library_sources


_ENTRY_SOURCE = """module main
from s3.v1.neural_atlas_v1 import atlas_relational_attention_forward
from s3.v1.neural_atlas_v1 import atlas_relational_attention_vjp
from s3.v1.neural_atlas_v1 import atlas_controller_alignment_forward
from s3.v1.neural_atlas_v1 import atlas_recurrent_controller_forward
from s3.v1.neural_atlas_v1 import atlas_recurrent_controller_vjp

export fn step_forward(
    rel_features: &[f64], rel_weights: &[f64], workspace_values: &[f64],
    salience_weights: &[f64], value_transform: &[f64], scores: &mut [f64],
    probabilities: &mut [f64], routed_values: &mut [f64], output_values: &mut [f64],
    sequence: i64, rel_dim: i64, val_dim: i64
) -> i64:
    return atlas_relational_attention_forward(
        rel_features, rel_weights, workspace_values, salience_weights,
        value_transform, scores, probabilities, routed_values,
        output_values, sequence, rel_dim, val_dim
    )

export fn step_backward(
    rel_features: &[f64], rel_weights: &[f64], workspace_values: &[f64],
    salience_weights: &[f64], value_transform: &[f64], probabilities: &[f64],
    routed_values: &[f64], grad_output: &[f64],
    grad_rel_weights: &mut [f64], grad_salience_weights: &mut [f64],
    grad_value_transform: &mut [f64], grad_workspace_values: &mut [f64],
    grad_routed: &mut [f64], grad_scores: &mut [f64],
    sequence: i64, rel_dim: i64, val_dim: i64
) -> i64:
    return atlas_relational_attention_vjp(
        rel_features, rel_weights, workspace_values, salience_weights,
        value_transform, probabilities, routed_values, grad_output,
        grad_rel_weights, grad_salience_weights, grad_value_transform,
        grad_workspace_values, grad_routed, grad_scores,
        sequence, rel_dim, val_dim
    )

export fn controller_alignment_forward(
    rel_features: &[f64], workspace_values: &[f64], candidate_outputs: &[f64],
    target_values: &[f64], alignment_features: &mut [f64],
    sequence: i64, rel_dim: i64, val_dim: i64, num_ops: i64, feat_dim: i64
) -> i64:
    return atlas_controller_alignment_forward(
        rel_features, workspace_values, candidate_outputs,
        target_values, alignment_features,
        sequence, rel_dim, val_dim, num_ops, feat_dim
    )

export fn controller_step_forward(
    prev_state: &[f64], features: &[f64], candidate_outputs: &[f64],
    target_values: &[f64], ctrl_params: &[f64], ctrl_scalars: &[f64],
    next_state: &mut [f64], op_probabilities: &mut [f64],
    mixed_output: &mut [f64], halt_out: &mut [f64],
    cells: i64, hidden_dim: i64, feat_dim: i64, num_ops: i64
) -> i64:
    return atlas_recurrent_controller_forward(
        prev_state, features, candidate_outputs, target_values,
        ctrl_params, ctrl_scalars, next_state, op_probabilities,
        mixed_output, halt_out, cells, hidden_dim, feat_dim, num_ops
    )

export fn controller_step_backward(
    prev_state: &[f64], features: &[f64], candidate_outputs: &[f64],
    target_values: &[f64], ctrl_params: &[f64], ctrl_scalars: &[f64],
    next_state: &[f64], op_probabilities: &[f64], halt_out: &[f64],
    grad_mixed_output: &[f64], grad_next_state: &[f64], grad_halt_out: &[f64],
    grad_ctrl_params: &mut [f64], grad_prev_state: &mut [f64],
    grad_features: &mut [f64], grad_candidate_outputs: &mut [f64],
    cells: i64, hidden_dim: i64, feat_dim: i64, num_ops: i64
) -> i64:
    return atlas_recurrent_controller_vjp(
        prev_state, features, candidate_outputs, target_values,
        ctrl_params, ctrl_scalars, next_state, op_probabilities, halt_out,
        grad_mixed_output, grad_next_state, grad_halt_out,
        grad_ctrl_params, grad_prev_state, grad_features, grad_candidate_outputs,
        cells, hidden_dim, feat_dim, num_ops
    )

fn main() -> i64:
    return 0
"""

REL_DIM_DEFAULT = 8
CTRL_FEAT_DIM_DEFAULT = 20
CTRL_HIDDEN_DIM_DEFAULT = 8
CTRL_NUM_OPS_DEFAULT = 6


def controller_parameter_count(
    hidden_dim: int = CTRL_HIDDEN_DIM_DEFAULT,
    feat_dim: int = CTRL_FEAT_DIM_DEFAULT,
    num_ops: int = CTRL_NUM_OPS_DEFAULT,
) -> int:
    """Return total flat parameter count for the S3 recurrent halting controller."""
    return (
        hidden_dim * hidden_dim
        + hidden_dim * feat_dim
        + hidden_dim
        + num_ops * hidden_dim
        + num_ops * feat_dim
        + num_ops
        + hidden_dim
        + 3
    )


@dataclass(frozen=True, slots=True)
class AtlasStepForwardResult:
    scores: list[float]
    probabilities: list[float]
    routed_values: list[float]
    output_values: list[float]
    sequence: int
    rel_dim: int
    val_dim: int
    backend: str


@dataclass(frozen=True, slots=True)
class AtlasStepBackwardResult:
    grad_rel_weights: list[float]
    grad_salience_weights: list[float]
    grad_value_transform: list[float]
    grad_workspace_values: list[float]
    grad_routed: list[float]
    grad_scores: list[float]
    backend: str


@dataclass(frozen=True, slots=True)
class AtlasControllerAlignmentResult:
    alignment_features: list[float]
    sequence: int
    backend: str


@dataclass(frozen=True, slots=True)
class AtlasControllerForwardResult:
    next_state: list[float]
    op_probabilities: list[float]
    mixed_output: list[float]
    halt_probability: float
    post_match: float
    backend: str


@dataclass(frozen=True, slots=True)
class AtlasControllerBackwardResult:
    grad_ctrl_params: list[float]
    grad_prev_state: list[float]
    grad_features: list[float]
    grad_candidate_outputs: list[float]
    backend: str


def build_relational_basis(
    sequence: int,
    representation: str = "C3_ATLAS_RELATIONAL_CONTENT",
    rel_dim: int = REL_DIM_DEFAULT,
) -> list[float]:
    """Construct the task-agnostic pairwise relational tensor Phi(i, j, n) of shape (n, n, rel_dim)."""
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 64:
        raise ValueError("sequence must be an integer in [1, 64]")
    if rel_dim != REL_DIM_DEFAULT:
        raise ValueError(f"rel_dim must be {REL_DIM_DEFAULT}")

    n = sequence
    denom_n1 = float(max(1, n - 1))
    half_shift = (n + 1) // 2
    out: list[float] = []

    if representation in {"C1_RAW_INDEX", "R2_GENERIC_POSITIONAL"}:
        for i in range(n):
            ui = i / denom_n1
            for j in range(n):
                uj = j / denom_n1
                diff = (j - i) / float(n)
                anti = (i + j - (n - 1)) / float(n)
                out.extend((
                    1.0,
                    ui,
                    uj,
                    diff,
                    diff * diff,
                    0.5 * (ui + uj),
                    anti * anti,
                    ui * uj,
                ))
        return out

    if representation in {"C2_V5_TRIG_ABSOLUTE", "C2_V5_TRIG_POS_ONLY"}:
        angles = [2.0 * math.pi * (k + 0.5) / float(n) for k in range(n)]
        for i in range(n):
            ci, si = math.cos(angles[i]), math.sin(angles[i])
            ui = i / denom_n1
            for j in range(n):
                cj, sj = math.cos(angles[j]), math.sin(angles[j])
                uj = j / denom_n1
                out.extend((
                    ci * cj,
                    si * sj,
                    ci * sj,
                    si * cj,
                    cj,
                    sj,
                    uj,
                    ui,
                ))
        return out

    if representation == "R3_GENERIC_RELATIVE_FOURIER":
        # Relative and anti-diagonal circular harmonics without discrete indicators
        # for reverse (j = n-1-i), rotate_half_left (j = (i+ceil(n/2))%n), or shift_left_1 (j = (i+1)%n).
        for i in range(n):
            ui = i / denom_n1
            for j in range(n):
                uj = j / denom_n1
                delta = (j - i) % n
                theta_rel = 2.0 * math.pi * delta / float(n)
                theta_sum = 2.0 * math.pi * ((i + j + 1) % n) / float(n)
                out.extend((
                    0.5 * (1.0 + math.cos(theta_sum)),
                    0.5 * (1.0 - math.cos(theta_rel)),
                    0.5 * (1.0 + math.sin(theta_rel)),
                    0.5 * (1.0 + math.cos(theta_rel)),
                    max(0.0, 1.0 - 2.0 * uj),
                    max(0.0, 2.0 * uj - 1.0),
                    math.cos(2.0 * theta_rel),
                    math.sin(2.0 * theta_rel),
                ))
        return out

    if representation in {"C3_ATLAS_RELATIONAL_CONTENT", "R1_STRUCTURED_RELATIONAL"}:
        for i in range(n):
            for j in range(n):
                delta = (j - i) % n
                anti_dev = abs((i + j) - (n - 1))
                d_half = min((delta - half_shift) % n, (half_shift - delta) % n)
                d_unit = min((delta - 1) % n, (1 - delta) % n)
                d_zero = min(delta, (n - delta) % n)

                phi_reflect = math.exp(-1.5 * (anti_dev * anti_dev))
                phi_half = math.exp(-1.5 * (d_half * d_half))
                phi_unit = math.exp(-1.5 * (d_unit * d_unit))
                phi_self = math.exp(-1.5 * (d_zero * d_zero))
                phi_first = math.exp(-4.0 * (j * j))
                phi_last = math.exp(-4.0 * ((n - 1 - j) * (n - 1 - j)))
                angle_rel = 2.0 * math.pi * delta / float(n)
                out.extend((
                    phi_reflect,
                    phi_half,
                    phi_unit,
                    phi_self,
                    phi_first,
                    phi_last,
                    math.cos(angle_rel),
                    math.sin(angle_rel),
                ))
        return out

    raise ValueError(f"unknown relational representation: {representation!r}")


class S3AtlasRuntime:
    """Compiled S3 execution runtime for ATLAS-RNM relational + content attention kernels."""

    def __init__(self, backend: str = "ir") -> None:
        if backend not in {"ir", "native"}:
            raise ValueError("backend must be 'ir' or 'native'")
        if backend == "native" and (
            platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}
        ):
            raise RuntimeError("native S3 ATLAS FFI requires Linux x86-64")
        self.backend = backend
        self.declared_backend = "s3_native_x86_64_ffi" if backend == "native" else "s3_reference_ir"
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._library: ctypes.CDLL | None = None
        sources = standard_library_sources(modules=("s3.v1.neural_atlas_v1",))
        sources["main.s3"] = _ENTRY_SOURCE
        self._compiled = compile_sources(sources, optimization=OptimizationLevel.O1)
        self._native: dict[str, Any] = {}
        self._template_so: Path | None = None
        self._active_session_so: Path | None = None
        self._session_counter: int = 0
        self._calls_in_session: int = 0
        self.total_native_sessions: int = 0
        self.total_ffi_calls: int = 0
        if backend == "native":
            self._temporary = tempfile.TemporaryDirectory(prefix="s3-neural-atlas-v1-")
            self._template_so = build_shared_library_from_compilation(
                self._compiled,
                Path(self._temporary.name) / "libs3_neural_atlas_v1_template.so",
                max_instructions=50_000_000,
            )
            self.reset_native_session()

    def reset_native_session(self) -> None:
        """Load a fresh isolated native .so session with its own 50,000,000 instruction budget."""
        if self.backend != "native" or self._temporary is None or self._template_so is None:
            return
        import shutil
        prev_so = self._active_session_so
        self._session_counter += 1
        self.total_native_sessions += 1
        self._calls_in_session = 0
        session_path = Path(self._temporary.name) / f"libs3_neural_atlas_v1_s{self._session_counter}.so"
        shutil.copy2(self._template_so, session_path)
        self._library = ctypes.CDLL(str(session_path))
        self._active_session_so = session_path
        if prev_so is not None and prev_so.exists():
            try:
                prev_so.unlink()
            except OSError:
                pass
        ptr = ctypes.POINTER(ctypes.c_double)
        i64 = ctypes.c_int64
        self._native["step_forward"] = self._bind(
            "__s3mod_main__step_forward", [ptr, i64] * 9 + [i64] * 3
        )
        self._native["step_backward"] = self._bind(
            "__s3mod_main__step_backward", [ptr, i64] * 14 + [i64] * 3
        )
        self._native["controller_alignment_forward"] = self._bind(
            "__s3mod_main__controller_alignment_forward", [ptr, i64] * 5 + [i64] * 5
        )
        self._native["controller_step_forward"] = self._bind(
            "__s3mod_main__controller_step_forward", [ptr, i64] * 10 + [i64] * 4
        )
        self._native["controller_step_backward"] = self._bind(
            "__s3mod_main__controller_step_backward", [ptr, i64] * 16 + [i64] * 4
        )

    def _bind(self, symbol: str, argtypes: list[Any]) -> Any:
        if self._library is None:
            raise RuntimeError("native S3 library is not loaded")
        fn = getattr(self._library, symbol)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int64
        return fn

    @staticmethod
    def _c_array(values: Sequence[float]) -> Any:
        return (ctypes.c_double * len(values))(*values)

    def close(self) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    @staticmethod
    def _validate_dims(sequence: int, rel_dim: int, val_dim: int) -> None:
        for name, val in (("sequence", sequence), ("rel_dim", rel_dim), ("val_dim", val_dim)):
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"{name} must be an integer")
        if not 1 <= sequence <= 64 or not 1 <= rel_dim <= 16 or not 1 <= val_dim <= 32:
            raise ValueError("ATLAS step dimensions exceed bounded S3 contract")
        if sequence * sequence * (rel_dim + val_dim) > 1_048_576:
            raise ValueError("ATLAS step work exceeds bounded S3 contract")

    @staticmethod
    def _copy_vec(values: Sequence[float], expected_len: int, label: str) -> list[float]:
        if len(values) != expected_len:
            raise ValueError(f"{label} length must be {expected_len}, got {len(values)}")
        copied = [float(x) for x in values]
        if any(not math.isfinite(x) or abs(x) > 1e100 for x in copied):
            raise ValueError(f"{label} must contain bounded finite values")
        return copied

    @staticmethod
    def _check_status(status: object, op: str) -> None:
        code = int(status)
        if code != 0:
            meanings = {
                1: "shape mismatch",
                2: "dimension or work limit",
                3: "non-finite or invalid numeric input",
            }
            raise ValueError(f"S3 ATLAS {op} failed ({code}: {meanings.get(code, 'unknown')})")

    def step_forward(
        self,
        rel_features: Sequence[float],
        rel_weights: Sequence[float],
        workspace_values: Sequence[float],
        salience_weights: Sequence[float],
        value_transform: Sequence[float],
        *,
        sequence: int,
        rel_dim: int = REL_DIM_DEFAULT,
        val_dim: int,
    ) -> AtlasStepForwardResult:
        self._validate_dims(sequence, rel_dim, val_dim)
        pairs = sequence * sequence
        cells = sequence * val_dim
        rf = self._copy_vec(rel_features, pairs * rel_dim, "rel_features")
        rw = self._copy_vec(rel_weights, rel_dim, "rel_weights")
        wv = self._copy_vec(workspace_values, cells, "workspace_values")
        sw = self._copy_vec(salience_weights, val_dim, "salience_weights")
        vt = self._copy_vec(value_transform, val_dim * val_dim, "value_transform")

        scores = [0.0] * pairs
        probabilities = [0.0] * pairs
        routed_values = [0.0] * cells
        output_values = [0.0] * cells

        if self.backend == "ir":
            status = execute_ir(
                self._compiled.ir,
                entry="__s3mod_main__step_forward",
                arguments=(
                    rf, rw, wv, sw, vt, scores, probabilities, routed_values, output_values,
                    sequence, rel_dim, val_dim,
                ),
            )
        else:
            if self._calls_in_session >= 80:
                self.reset_native_session()
            self._calls_in_session += 1
            self.total_ffi_calls += 1
            bufs = [
                self._c_array(v)
                for v in (rf, rw, wv, sw, vt, scores, probabilities, routed_values, output_values)
            ]
            lengths = [len(rf), len(rw), len(wv), len(sw), len(vt), pairs, pairs, cells, cells]
            call_args: list[Any] = []
            for b, ln in zip(bufs, lengths):
                call_args.extend((b, ln))
            call_args.extend((sequence, rel_dim, val_dim))
            status = self._native["step_forward"](*call_args)
            scores = list(bufs[5])
            probabilities = list(bufs[6])
            routed_values = list(bufs[7])
            output_values = list(bufs[8])

        self._check_status(status, "step_forward")
        return AtlasStepForwardResult(
            scores=scores,
            probabilities=probabilities,
            routed_values=routed_values,
            output_values=output_values,
            sequence=sequence,
            rel_dim=rel_dim,
            val_dim=val_dim,
            backend=self.declared_backend,
        )

    def step_backward(
        self,
        rel_features: Sequence[float],
        rel_weights: Sequence[float],
        workspace_values: Sequence[float],
        salience_weights: Sequence[float],
        value_transform: Sequence[float],
        probabilities: Sequence[float],
        routed_values: Sequence[float],
        grad_output: Sequence[float],
        *,
        sequence: int,
        rel_dim: int = REL_DIM_DEFAULT,
        val_dim: int,
    ) -> AtlasStepBackwardResult:
        self._validate_dims(sequence, rel_dim, val_dim)
        pairs = sequence * sequence
        cells = sequence * val_dim
        rf = self._copy_vec(rel_features, pairs * rel_dim, "rel_features")
        rw = self._copy_vec(rel_weights, rel_dim, "rel_weights")
        wv = self._copy_vec(workspace_values, cells, "workspace_values")
        sw = self._copy_vec(salience_weights, val_dim, "salience_weights")
        vt = self._copy_vec(value_transform, val_dim * val_dim, "value_transform")
        pr = self._copy_vec(probabilities, pairs, "probabilities")
        rv = self._copy_vec(routed_values, cells, "routed_values")
        go = self._copy_vec(grad_output, cells, "grad_output")

        g_rw = [0.0] * rel_dim
        g_sw = [0.0] * val_dim
        g_vt = [0.0] * (val_dim * val_dim)
        g_wv = [0.0] * cells
        g_rv = [0.0] * cells
        g_sc = [0.0] * pairs

        if self.backend == "ir":
            status = execute_ir(
                self._compiled.ir,
                entry="__s3mod_main__step_backward",
                arguments=(
                    rf, rw, wv, sw, vt, pr, rv, go,
                    g_rw, g_sw, g_vt, g_wv, g_rv, g_sc,
                    sequence, rel_dim, val_dim,
                ),
            )
        else:
            if self._calls_in_session >= 80:
                self.reset_native_session()
            self._calls_in_session += 1
            self.total_ffi_calls += 1
            all_vecs = (rf, rw, wv, sw, vt, pr, rv, go, g_rw, g_sw, g_vt, g_wv, g_rv, g_sc)
            bufs = [self._c_array(v) for v in all_vecs]
            call_args: list[Any] = []
            for b, v in zip(bufs, all_vecs):
                call_args.extend((b, len(v)))
            call_args.extend((sequence, rel_dim, val_dim))
            status = self._native["step_backward"](*call_args)
            g_rw = list(bufs[8])
            g_sw = list(bufs[9])
            g_vt = list(bufs[10])
            g_wv = list(bufs[11])
            g_rv = list(bufs[12])
            g_sc = list(bufs[13])

        self._check_status(status, "step_backward")
        return AtlasStepBackwardResult(
            grad_rel_weights=g_rw,
            grad_salience_weights=g_sw,
            grad_value_transform=g_vt,
            grad_workspace_values=g_wv,
            grad_routed=g_rv,
            grad_scores=g_sc,
            backend=self.declared_backend,
        )

    def controller_alignment_forward(
        self,
        rel_features: Sequence[float],
        workspace_values: Sequence[float],
        candidate_outputs: Sequence[float],
        target_values: Sequence[float],
        *,
        sequence: int,
        rel_dim: int = REL_DIM_DEFAULT,
        val_dim: int,
        num_ops: int = CTRL_NUM_OPS_DEFAULT,
        feat_dim: int = CTRL_FEAT_DIM_DEFAULT,
    ) -> AtlasControllerAlignmentResult:
        self._validate_dims(sequence, rel_dim, val_dim)
        if num_ops != CTRL_NUM_OPS_DEFAULT or feat_dim != CTRL_FEAT_DIM_DEFAULT:
            raise ValueError("ATLAS controller alignment dimensions exceed bounded S3 contract")
        pairs = sequence * sequence
        cells = sequence * val_dim
        rf = self._copy_vec(rel_features, pairs * rel_dim, "rel_features")
        wv = self._copy_vec(workspace_values, cells, "workspace_values")
        co = self._copy_vec(candidate_outputs, num_ops * cells, "candidate_outputs")
        tv = self._copy_vec(target_values, cells, "target_values")
        af = [0.0] * feat_dim

        if self.backend == "ir":
            status = execute_ir(
                self._compiled.ir,
                entry="__s3mod_main__controller_alignment_forward",
                arguments=(rf, wv, co, tv, af, sequence, rel_dim, val_dim, num_ops, feat_dim),
            )
        else:
            if self._calls_in_session >= 80:
                self.reset_native_session()
            self._calls_in_session += 1
            self.total_ffi_calls += 1
            all_vecs = (rf, wv, co, tv, af)
            bufs = [self._c_array(v) for v in all_vecs]
            call_args: list[Any] = []
            for b, v in zip(bufs, all_vecs):
                call_args.extend((b, len(v)))
            call_args.extend((sequence, rel_dim, val_dim, num_ops, feat_dim))
            status = self._native["controller_alignment_forward"](*call_args)
            af = list(bufs[4])

        self._check_status(status, "controller_alignment_forward")
        return AtlasControllerAlignmentResult(
            alignment_features=af,
            sequence=sequence,
            backend=self.declared_backend,
        )

    def controller_step_forward(
        self,
        prev_state: Sequence[float],
        features: Sequence[float],
        candidate_outputs: Sequence[float],
        target_values: Sequence[float],
        ctrl_params: Sequence[float],
        *,
        sequence: int,
        val_dim: int,
        hidden_dim: int = CTRL_HIDDEN_DIM_DEFAULT,
        feat_dim: int = CTRL_FEAT_DIM_DEFAULT,
        num_ops: int = CTRL_NUM_OPS_DEFAULT,
        inv_temperature: float = 1.0,
    ) -> AtlasControllerForwardResult:
        if not 1 <= sequence <= 64 or not 1 <= val_dim <= 32:
            raise ValueError("sequence or val_dim out of bounds")
        if not 1 <= hidden_dim <= 32 or not 1 <= feat_dim <= 64 or not 1 <= num_ops <= 16:
            raise ValueError("controller dimensions out of bounds")
        if not math.isfinite(inv_temperature) or inv_temperature <= 0.0:
            raise ValueError("inv_temperature must be positive and finite")
        cells = sequence * val_dim
        total_params = controller_parameter_count(hidden_dim, feat_dim, num_ops)
        ps = self._copy_vec(prev_state, hidden_dim, "prev_state")
        ft = self._copy_vec(features, feat_dim, "features")
        co = self._copy_vec(candidate_outputs, num_ops * cells, "candidate_outputs")
        tv = self._copy_vec(target_values, cells, "target_values")
        cp = self._copy_vec(ctrl_params, total_params, "ctrl_params")
        cs = [float(inv_temperature), 1.0 / float(sequence)]

        ns = [0.0] * hidden_dim
        op_p = [0.0] * num_ops
        mo = [0.0] * cells
        ho = [0.0] * 2

        if self.backend == "ir":
            status = execute_ir(
                self._compiled.ir,
                entry="__s3mod_main__controller_step_forward",
                arguments=(
                    ps, ft, co, tv, cp, cs, ns, op_p, mo, ho,
                    cells, hidden_dim, feat_dim, num_ops,
                ),
            )
        else:
            if self._calls_in_session >= 80:
                self.reset_native_session()
            self._calls_in_session += 1
            self.total_ffi_calls += 1
            all_vecs = (ps, ft, co, tv, cp, cs, ns, op_p, mo, ho)
            bufs = [self._c_array(v) for v in all_vecs]
            call_args: list[Any] = []
            for b, v in zip(bufs, all_vecs):
                call_args.extend((b, len(v)))
            call_args.extend((cells, hidden_dim, feat_dim, num_ops))
            status = self._native["controller_step_forward"](*call_args)
            ns = list(bufs[6])
            op_p = list(bufs[7])
            mo = list(bufs[8])
            ho = list(bufs[9])

        self._check_status(status, "controller_step_forward")
        return AtlasControllerForwardResult(
            next_state=ns,
            op_probabilities=op_p,
            mixed_output=mo,
            halt_probability=float(ho[0]),
            post_match=float(ho[1]),
            backend=self.declared_backend,
        )

    def controller_step_backward(
        self,
        prev_state: Sequence[float],
        features: Sequence[float],
        candidate_outputs: Sequence[float],
        target_values: Sequence[float],
        ctrl_params: Sequence[float],
        next_state: Sequence[float],
        op_probabilities: Sequence[float],
        halt_probability: float,
        post_match: float,
        grad_mixed_output: Sequence[float],
        grad_next_state: Sequence[float],
        grad_halt_probability: float,
        grad_post_match: float = 0.0,
        *,
        sequence: int,
        val_dim: int,
        hidden_dim: int = CTRL_HIDDEN_DIM_DEFAULT,
        feat_dim: int = CTRL_FEAT_DIM_DEFAULT,
        num_ops: int = CTRL_NUM_OPS_DEFAULT,
        inv_temperature: float = 1.0,
    ) -> AtlasControllerBackwardResult:
        cells = sequence * val_dim
        total_params = controller_parameter_count(hidden_dim, feat_dim, num_ops)
        ps = self._copy_vec(prev_state, hidden_dim, "prev_state")
        ft = self._copy_vec(features, feat_dim, "features")
        co = self._copy_vec(candidate_outputs, num_ops * cells, "candidate_outputs")
        tv = self._copy_vec(target_values, cells, "target_values")
        cp = self._copy_vec(ctrl_params, total_params, "ctrl_params")
        cs = [float(inv_temperature), 1.0 / float(sequence)]
        ns = self._copy_vec(next_state, hidden_dim, "next_state")
        op_p = self._copy_vec(op_probabilities, num_ops, "op_probabilities")
        ho = self._copy_vec([halt_probability, post_match], 2, "halt_out")
        g_mo = self._copy_vec(grad_mixed_output, cells, "grad_mixed_output")
        g_ns = self._copy_vec(grad_next_state, hidden_dim, "grad_next_state")
        g_ho = self._copy_vec([grad_halt_probability, grad_post_match], 2, "grad_halt_out")

        g_cp = [0.0] * total_params
        g_ps = [0.0] * hidden_dim
        g_ft = [0.0] * feat_dim
        g_co = [0.0] * (num_ops * cells)

        if self.backend == "ir":
            status = execute_ir(
                self._compiled.ir,
                entry="__s3mod_main__controller_step_backward",
                arguments=(
                    ps, ft, co, tv, cp, cs, ns, op_p, ho, g_mo, g_ns, g_ho,
                    g_cp, g_ps, g_ft, g_co,
                    cells, hidden_dim, feat_dim, num_ops,
                ),
            )
        else:
            if self._calls_in_session >= 80:
                self.reset_native_session()
            self._calls_in_session += 1
            self.total_ffi_calls += 1
            all_vecs = (
                ps, ft, co, tv, cp, cs, ns, op_p, ho, g_mo, g_ns, g_ho,
                g_cp, g_ps, g_ft, g_co,
            )
            bufs = [self._c_array(v) for v in all_vecs]
            call_args: list[Any] = []
            for b, v in zip(bufs, all_vecs):
                call_args.extend((b, len(v)))
            call_args.extend((cells, hidden_dim, feat_dim, num_ops))
            status = self._native["controller_step_backward"](*call_args)
            g_cp = list(bufs[12])
            g_ps = list(bufs[13])
            g_ft = list(bufs[14])
            g_co = list(bufs[15])

        self._check_status(status, "controller_step_backward")
        return AtlasControllerBackwardResult(
            grad_ctrl_params=g_cp,
            grad_prev_state=g_ps,
            grad_features=g_ft,
            grad_candidate_outputs=g_co,
            backend=self.declared_backend,
        )
