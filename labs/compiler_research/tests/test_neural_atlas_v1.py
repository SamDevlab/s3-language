"""Unit and differential tests for s3.v1.neural_atlas_v1 (ATLAS-RNM S3 kernels)."""

from __future__ import annotations

import math
import platform
import pytest

from labs.compiler_research.neural_atlas_v1 import (
    CTRL_FEAT_DIM_DEFAULT,
    CTRL_HIDDEN_DIM_DEFAULT,
    CTRL_NUM_OPS_DEFAULT,
    REL_DIM_DEFAULT,
    S3AtlasRuntime,
    build_relational_basis,
    controller_parameter_count,
)
from labs.compiler_research.stdlib import standard_library_manifest


def _loss_scalar(outputs: list[float], weights: list[float]) -> float:
    return sum(o * w for o, w in zip(outputs, weights))


def test_atlas_v1_registered_in_stdlib_manifest() -> None:
    manifest = standard_library_manifest()
    mod = next(item for item in manifest if item.module_id == "s3.v1.neural_atlas_v1")
    assert mod.exports == (
        "atlas_relational_attention_forward",
        "atlas_relational_attention_vjp",
        "atlas_controller_alignment_forward",
        "atlas_recurrent_controller_forward",
        "atlas_recurrent_controller_vjp",
    )


def test_atlas_v1_forward_and_vjp_finite_differences() -> None:
    rt = S3AtlasRuntime(backend="ir")
    try:
        seq = 4
        rel_dim = REL_DIM_DEFAULT
        val_dim = 5
        rf = build_relational_basis(seq, "C3_ATLAS_RELATIONAL_CONTENT", rel_dim)
        rw = [0.25, -0.4, 0.15, 0.3, -0.2, 0.1, 0.35, -0.15]
        wv = [
            0.7, 0.1, 0.05, 0.1, 0.05,
            0.05, 0.6, 0.2, 0.1, 0.05,
            0.1, 0.1, 0.5, 0.2, 0.1,
            0.05, 0.05, 0.1, 0.15, 0.65,
        ]
        sw = [-0.3, 0.1, 0.25, 0.4, 0.8]
        vt = [
            (1.0 if r == c else 0.05 * ((r * 3 + c) % 5 - 2))
            for r in range(val_dim)
            for c in range(val_dim)
        ]
        upstream = [
            0.1 * ((i * 7 + c * 3) % 11 - 5)
            for i in range(seq)
            for c in range(val_dim)
        ]

        fwd = rt.step_forward(
            rf, rw, wv, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim
        )
        assert fwd.backend == "s3_reference_ir"
        for q in range(seq):
            row_p = fwd.probabilities[q * seq : (q + 1) * seq]
            assert abs(sum(row_p) - 1.0) < 1e-12

        bwd = rt.step_backward(
            rf, rw, wv, sw, vt, fwd.probabilities, fwd.routed_values, upstream,
            sequence=seq, rel_dim=rel_dim, val_dim=val_dim,
        )
        assert bwd.backend == "s3_reference_ir"

        eps = 1e-6
        # 1. Check grad_rel_weights
        for idx in range(rel_dim):
            rw_p, rw_m = list(rw), list(rw)
            rw_p[idx] += eps
            rw_m[idx] -= eps
            lp = _loss_scalar(
                rt.step_forward(rf, rw_p, wv, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            lm = _loss_scalar(
                rt.step_forward(rf, rw_m, wv, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            num = (lp - lm) / (2.0 * eps)
            assert abs(num - bwd.grad_rel_weights[idx]) < 1e-6, (idx, num, bwd.grad_rel_weights[idx])

        # 2. Check grad_salience_weights
        for idx in range(val_dim):
            sw_p, sw_m = list(sw), list(sw)
            sw_p[idx] += eps
            sw_m[idx] -= eps
            lp = _loss_scalar(
                rt.step_forward(rf, rw, wv, sw_p, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            lm = _loss_scalar(
                rt.step_forward(rf, rw, wv, sw_m, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            num = (lp - lm) / (2.0 * eps)
            assert abs(num - bwd.grad_salience_weights[idx]) < 1e-6, (idx, num, bwd.grad_salience_weights[idx])

        # 3. Check grad_value_transform
        for idx in range(val_dim * val_dim):
            vt_p, vt_m = list(vt), list(vt)
            vt_p[idx] += eps
            vt_m[idx] -= eps
            lp = _loss_scalar(
                rt.step_forward(rf, rw, wv, sw, vt_p, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            lm = _loss_scalar(
                rt.step_forward(rf, rw, wv, sw, vt_m, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            num = (lp - lm) / (2.0 * eps)
            assert abs(num - bwd.grad_value_transform[idx]) < 1e-6, (idx, num, bwd.grad_value_transform[idx])

        # 4. Check grad_workspace_values
        for idx in range(seq * val_dim):
            wv_p, wv_m = list(wv), list(wv)
            wv_p[idx] += eps
            wv_m[idx] -= eps
            lp = _loss_scalar(
                rt.step_forward(rf, rw, wv_p, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            lm = _loss_scalar(
                rt.step_forward(rf, rw, wv_m, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim).output_values,
                upstream,
            )
            num = (lp - lm) / (2.0 * eps)
            assert abs(num - bwd.grad_workspace_values[idx]) < 1e-6, (idx, num, bwd.grad_workspace_values[idx])
    finally:
        rt.close()


def test_atlas_v1_two_step_shared_weight_bptt_finite_differences() -> None:
    """Verify backpropagation through time across 2 iterative steps sharing weights."""
    rt = S3AtlasRuntime(backend="ir")
    try:
        seq = 3
        rel_dim = REL_DIM_DEFAULT
        val_dim = 4
        rf = build_relational_basis(seq, "C3_ATLAS_RELATIONAL_CONTENT", rel_dim)
        rw = [0.4, -0.2, 0.1, 0.05, -0.1, 0.2, 0.15, -0.05]
        sw = [-0.2, 0.0, 0.3, 0.6]
        vt = [1.0 if r == c else 0.02 * (r - c) for r in range(val_dim) for c in range(val_dim)]
        h0 = [
            0.8, 0.1, 0.05, 0.05,
            0.1, 0.7, 0.1, 0.1,
            0.05, 0.1, 0.15, 0.7,
        ]
        upstream = [0.2, -0.1, 0.05, -0.15] * seq

        def run_2steps(rw_vec: list[float], sw_vec: list[float], vt_vec: list[float]) -> float:
            s1 = rt.step_forward(rf, rw_vec, h0, sw_vec, vt_vec, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
            s2 = rt.step_forward(rf, rw_vec, s1.output_values, sw_vec, vt_vec, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
            return _loss_scalar(s2.output_values, upstream)

        s1 = rt.step_forward(rf, rw, h0, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
        s2 = rt.step_forward(rf, rw, s1.output_values, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
        b2 = rt.step_backward(
            rf, rw, s1.output_values, sw, vt, s2.probabilities, s2.routed_values, upstream,
            sequence=seq, rel_dim=rel_dim, val_dim=val_dim,
        )
        b1 = rt.step_backward(
            rf, rw, h0, sw, vt, s1.probabilities, s1.routed_values, b2.grad_workspace_values,
            sequence=seq, rel_dim=rel_dim, val_dim=val_dim,
        )
        total_grw = [a + b for a, b in zip(b1.grad_rel_weights, b2.grad_rel_weights)]
        total_gsw = [a + b for a, b in zip(b1.grad_salience_weights, b2.grad_salience_weights)]

        eps = 1e-6
        for idx in range(rel_dim):
            rw_p, rw_m = list(rw), list(rw)
            rw_p[idx] += eps
            rw_m[idx] -= eps
            num = (run_2steps(rw_p, sw, vt) - run_2steps(rw_m, sw, vt)) / (2.0 * eps)
            assert abs(num - total_grw[idx]) < 1e-6, (idx, num, total_grw[idx])

        for idx in range(val_dim):
            sw_p, sw_m = list(sw), list(sw)
            sw_p[idx] += eps
            sw_m[idx] -= eps
            num = (run_2steps(rw, sw_p, vt) - run_2steps(rw, sw_m, vt)) / (2.0 * eps)
            assert abs(num - total_gsw[idx]) < 1e-6, (idx, num, total_gsw[idx])
    finally:
        rt.close()


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="Linux x86-64 native FFI required",
)
def test_atlas_v1_ir_and_native_x86_64_ffi_parity() -> None:
    rt_ir = S3AtlasRuntime(backend="ir")
    rt_nat = S3AtlasRuntime(backend="native")
    try:
        seq = 5
        rel_dim = REL_DIM_DEFAULT
        val_dim = 6
        rf = build_relational_basis(seq, "C3_ATLAS_RELATIONAL_CONTENT", rel_dim)
        rw = [0.5, -0.3, 0.2, -0.1, 0.4, -0.25, 0.15, -0.05]
        wv = [float((i * 5 + c) % 7) / 7.0 for i in range(seq) for c in range(val_dim)]
        sw = [0.1 * c for c in range(val_dim)]
        vt = [1.0 if r == c else 0.01 * (r + c) for r in range(val_dim) for c in range(val_dim)]
        upstream = [0.05 * ((i * 3 - c) % 5 - 2) for i in range(seq) for c in range(val_dim)]

        f_ir = rt_ir.step_forward(rf, rw, wv, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
        f_nat = rt_nat.step_forward(rf, rw, wv, sw, vt, sequence=seq, rel_dim=rel_dim, val_dim=val_dim)
        assert f_ir.backend == "s3_reference_ir"
        assert f_nat.backend == "s3_native_x86_64_ffi"

        for a, b in zip(f_ir.output_values, f_nat.output_values):
            assert abs(a - b) <= 1e-15
        for a, b in zip(f_ir.probabilities, f_nat.probabilities):
            assert abs(a - b) <= 1e-15

        b_ir = rt_ir.step_backward(
            rf, rw, wv, sw, vt, f_ir.probabilities, f_ir.routed_values, upstream,
            sequence=seq, rel_dim=rel_dim, val_dim=val_dim,
        )
        b_nat = rt_nat.step_backward(
            rf, rw, wv, sw, vt, f_nat.probabilities, f_nat.routed_values, upstream,
            sequence=seq, rel_dim=rel_dim, val_dim=val_dim,
        )
        for field in ("grad_rel_weights", "grad_salience_weights", "grad_value_transform", "grad_workspace_values"):
            for a, b in zip(getattr(b_ir, field), getattr(b_nat, field)):
                assert abs(a - b) <= 1e-15
    finally:
        rt_ir.close()
        rt_nat.close()


def test_atlas_v1_rejects_invalid_shapes_and_non_finite_values() -> None:
    rt = S3AtlasRuntime(backend="ir")
    try:
        with pytest.raises(ValueError, match="dimensions exceed"):
            rt.step_forward([], [], [], [], [], sequence=0, rel_dim=8, val_dim=4)
        rf = build_relational_basis(2, "C3_ATLAS_RELATIONAL_CONTENT", 8)
        with pytest.raises(ValueError, match="finite"):
            rt.step_forward(
                rf,
                [float("nan")] * 8,
                [0.0] * 8,
                [0.0] * 4,
                [0.0] * 16,
                sequence=2,
                rel_dim=8,
                val_dim=4,
            )
    finally:
        rt.close()


def test_atlas_controller_alignment_and_representations() -> None:
    rt = S3AtlasRuntime(backend="ir")
    try:
        seq = 4
        val_dim = 5
        num_ops = CTRL_NUM_OPS_DEFAULT
        cells = seq * val_dim
        wv = [1.0 if c == (q % val_dim) else 0.0 for q in range(seq) for c in range(val_dim)]
        # Make candidate 0 equal to target (1-step match = 1.0)
        tv = [1.0 if c == ((seq - 1 - q) % val_dim) else 0.0 for q in range(seq) for c in range(val_dim)]
        candidates: list[float] = []
        for op in range(num_ops):
            if op == 0:
                candidates.extend(tv)
            else:
                candidates.extend(wv)

        for rep in ("R1_STRUCTURED_RELATIONAL", "R2_GENERIC_POSITIONAL", "R3_GENERIC_RELATIVE_FOURIER"):
            rf = build_relational_basis(seq, rep, REL_DIM_DEFAULT)
            res = rt.controller_alignment_forward(
                rf, wv, candidates, tv, sequence=seq, val_dim=val_dim
            )
            assert len(res.alignment_features) == CTRL_FEAT_DIM_DEFAULT
            assert abs(res.alignment_features[1] - 1.0) < 1e-12
            assert res.alignment_features[19] == 0.0
    finally:
        rt.close()


def test_atlas_recurrent_controller_forward_and_vjp_finite_differences() -> None:
    rt = S3AtlasRuntime(backend="ir")
    try:
        seq = 3
        val_dim = 4
        cells = seq * val_dim
        hidden_dim = 4
        feat_dim = 6
        num_ops = 3
        total_params = controller_parameter_count(hidden_dim, feat_dim, num_ops)

        prev_state = [0.2, -0.15, 0.3, -0.25]
        features = [0.35, 0.85, 0.15, 0.4, -0.2, 1.0]
        candidate_outputs = [
            0.1 + 0.05 * ((op * 7 + c * 3) % 11)
            for op in range(num_ops)
            for c in range(cells)
        ]
        target_values = [
            1.0 if (c % val_dim) == ((c // val_dim + 1) % val_dim) else 0.0
            for c in range(cells)
        ]
        ctrl_params = [
            0.08 * math.sin(0.7 * idx + 0.3)
            for idx in range(total_params)
        ]
        inv_temp = 1.4

        up_mixed = [0.07 * ((c * 5 + 1) % 9 - 4) for c in range(cells)]
        up_state = [0.12, -0.09, 0.05, -0.14]
        up_halt = 0.45
        up_post = -0.2

        def scalar_objective(
            ps_v: list[float],
            ft_v: list[float],
            co_v: list[float],
            cp_v: list[float],
        ) -> float:
            f = rt.controller_step_forward(
                ps_v, ft_v, co_v, target_values, cp_v,
                sequence=seq, val_dim=val_dim,
                hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
                inv_temperature=inv_temp,
            )
            return (
                _loss_scalar(f.mixed_output, up_mixed)
                + _loss_scalar(f.next_state, up_state)
                + up_halt * f.halt_probability
                + up_post * f.post_match
            )

        fwd = rt.controller_step_forward(
            prev_state, features, candidate_outputs, target_values, ctrl_params,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=inv_temp,
        )
        assert abs(sum(fwd.op_probabilities) - 1.0) < 1e-12
        assert 0.0 < fwd.halt_probability < 1.0

        bwd = rt.controller_step_backward(
            prev_state, features, candidate_outputs, target_values, ctrl_params,
            fwd.next_state, fwd.op_probabilities, fwd.halt_probability, fwd.post_match,
            up_mixed, up_state, up_halt, up_post,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=inv_temp,
        )

        eps = 1e-6
        for idx in range(0, total_params, 3):
            cp_p, cp_m = list(ctrl_params), list(ctrl_params)
            cp_p[idx] += eps
            cp_m[idx] -= eps
            num = (
                scalar_objective(prev_state, features, candidate_outputs, cp_p)
                - scalar_objective(prev_state, features, candidate_outputs, cp_m)
            ) / (2.0 * eps)
            assert abs(num - bwd.grad_ctrl_params[idx]) < 1e-6, (idx, num, bwd.grad_ctrl_params[idx])

        for idx in range(hidden_dim):
            ps_p, ps_m = list(prev_state), list(prev_state)
            ps_p[idx] += eps
            ps_m[idx] -= eps
            num = (
                scalar_objective(ps_p, features, candidate_outputs, ctrl_params)
                - scalar_objective(ps_m, features, candidate_outputs, ctrl_params)
            ) / (2.0 * eps)
            assert abs(num - bwd.grad_prev_state[idx]) < 1e-6, (idx, num, bwd.grad_prev_state[idx])

        for idx in range(feat_dim):
            ft_p, ft_m = list(features), list(features)
            ft_p[idx] += eps
            ft_m[idx] -= eps
            num = (
                scalar_objective(prev_state, ft_p, candidate_outputs, ctrl_params)
                - scalar_objective(prev_state, ft_m, candidate_outputs, ctrl_params)
            ) / (2.0 * eps)
            assert abs(num - bwd.grad_features[idx]) < 1e-6, (idx, num, bwd.grad_features[idx])

        for idx in range(0, num_ops * cells, 3):
            co_p, co_m = list(candidate_outputs), list(candidate_outputs)
            co_p[idx] += eps
            co_m[idx] -= eps
            num = (
                scalar_objective(prev_state, features, co_p, ctrl_params)
                - scalar_objective(prev_state, features, co_m, ctrl_params)
            ) / (2.0 * eps)
            assert abs(num - bwd.grad_candidate_outputs[idx]) < 1e-6, (idx, num, bwd.grad_candidate_outputs[idx])
    finally:
        rt.close()


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="Linux x86-64 native FFI required",
)
def test_atlas_controller_ir_and_native_x86_64_ffi_parity() -> None:
    rt_ir = S3AtlasRuntime(backend="ir")
    rt_nat = S3AtlasRuntime(backend="native")
    try:
        seq = 5
        val_dim = 6
        cells = seq * val_dim
        hidden_dim = CTRL_HIDDEN_DIM_DEFAULT
        feat_dim = CTRL_FEAT_DIM_DEFAULT
        num_ops = CTRL_NUM_OPS_DEFAULT
        total_params = controller_parameter_count(hidden_dim, feat_dim, num_ops)

        rf = build_relational_basis(seq, "R1_STRUCTURED_RELATIONAL", REL_DIM_DEFAULT)
        wv = [float((q * 3 + c) % 7) / 7.0 for q in range(seq) for c in range(val_dim)]
        co = [float((op * 5 + idx) % 11) / 11.0 for op in range(num_ops) for idx in range(cells)]
        tv = [1.0 if c == (q % val_dim) else 0.0 for q in range(seq) for c in range(val_dim)]

        al_ir = rt_ir.controller_alignment_forward(rf, wv, co, tv, sequence=seq, val_dim=val_dim)
        al_nat = rt_nat.controller_alignment_forward(rf, wv, co, tv, sequence=seq, val_dim=val_dim)
        for a, b in zip(al_ir.alignment_features, al_nat.alignment_features):
            assert abs(a - b) <= 1e-15

        ps = [0.05 * (i - 3) for i in range(hidden_dim)]
        cp = [0.04 * math.cos(0.3 * i) for i in range(total_params)]
        f_ir = rt_ir.controller_step_forward(
            ps, al_ir.alignment_features, co, tv, cp,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=1.5,
        )
        f_nat = rt_nat.controller_step_forward(
            ps, al_nat.alignment_features, co, tv, cp,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=1.5,
        )
        for a, b in zip(f_ir.next_state, f_nat.next_state):
            assert abs(a - b) <= 1e-15
        for a, b in zip(f_ir.op_probabilities, f_nat.op_probabilities):
            assert abs(a - b) <= 1e-15
        for a, b in zip(f_ir.mixed_output, f_nat.mixed_output):
            assert abs(a - b) <= 1e-15
        assert abs(f_ir.halt_probability - f_nat.halt_probability) <= 1e-15

        up_mo = [0.02 * ((i % 7) - 3) for i in range(cells)]
        up_ns = [0.03 * (i - 2) for i in range(hidden_dim)]
        b_ir = rt_ir.controller_step_backward(
            ps, al_ir.alignment_features, co, tv, cp,
            f_ir.next_state, f_ir.op_probabilities, f_ir.halt_probability, f_ir.post_match,
            up_mo, up_ns, 0.3, -0.1,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=1.5,
        )
        b_nat = rt_nat.controller_step_backward(
            ps, al_nat.alignment_features, co, tv, cp,
            f_nat.next_state, f_nat.op_probabilities, f_nat.halt_probability, f_nat.post_match,
            up_mo, up_ns, 0.3, -0.1,
            sequence=seq, val_dim=val_dim,
            hidden_dim=hidden_dim, feat_dim=feat_dim, num_ops=num_ops,
            inv_temperature=1.5,
        )
        for a, b in zip(b_ir.grad_ctrl_params, b_nat.grad_ctrl_params):
            assert abs(a - b) <= 1e-15
        for a, b in zip(b_ir.grad_prev_state, b_nat.grad_prev_state):
            assert abs(a - b) <= 1e-15
    finally:
        rt_ir.close()
        rt_nat.close()
