"""V7 tests for S3ComputeRuntime loop-hybrid mode, GF(2) CA, Hashlife V3, and GPU CPU fallback."""

from __future__ import annotations

import hashlib
import platform
from array import array
from pathlib import Path

import pytest

from bootstrap.s3.compute import KernelTrapError, S3ComputeRuntime
from labs.gpu.runtime import execute_with_cpu_fallback
from labs.predictive.predictive_gf2_s3 import get_s3_gf2_library
from labs.predictive.predictive_hashlife_v2 import HashlifeV3Engine, run_hashlife_v3_finite_grid

ROOT = Path(__file__).resolve().parents[1]
IS_NATIVE_LINUX_X86 = platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}


def _conway_ref_step(buf: list[int], w: int, h: int) -> list[int]:
    out = [0] * (w * h)
    for r in range(h):
        for c in range(w):
            nbrs = 0
            for dr in (-1, 0, 1):
                rr = r + dr
                if not (0 <= rr < h):
                    continue
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    cc = c + dc
                    if 0 <= cc < w:
                        nbrs += buf[rr * w + cc]
            out[r * w + c] = 1 if (nbrs == 3 or (buf[r * w + c] == 1 and nbrs == 2)) else 0
    return out


def _stencil_ref_step(buf: list[int], w: int, h: int) -> list[int]:
    out = [0] * (w * h)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            idx = r * w + c
            out[idx] = (buf[idx] + buf[idx - w] + buf[idx + w] + buf[idx - 1] + buf[idx + 1] + 2) // 5
    return out


def _cyclic_ternary_ref_step(buf: list[int], w: int, h: int) -> list[int]:
    out = [0] * (w * h)
    for row in range(h):
        for col in range(w):
            index = row * w + col
            cell = buf[index]
            target = (cell + 1) % 3
            found = any(
                buf[rr * w + cc] == target
                for rr in range(max(0, row - 1), min(h, row + 2))
                for cc in range(max(0, col - 1), min(w, col + 2))
                if rr != row or cc != col
            )
            out[index] = target if found else cell
    return out


@pytest.mark.skipif(not IS_NATIVE_LINUX_X86, reason="S3 Compute native tests require Linux x86-64")
def test_compute_loop_hybrid_parity_and_trap_preservation() -> None:
    conway_src = (ROOT / "examples/compute/conway.s3").read_text(encoding="utf-8")
    stencil_src = (ROOT / "examples/compute/stencil5point.s3").read_text(encoding="utf-8")

    rt_default = S3ComputeRuntime(backend="native")
    rt_v7 = S3ComputeRuntime(
        backend="native",
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    rt_trap = S3ComputeRuntime(
        backend="native",
        max_instructions=100,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    try:
        w, h = 16, 16
        conway_def = rt_default.prepare_kernel(conway_src, "conway_step")
        conway_v7 = rt_v7.prepare_kernel(conway_src, "conway_step")
        state = [1 if ((r * 7 + c * 11) % 5 == 0) else 0 for r in range(h) for c in range(w)]
        expected_conway = list(state)
        for _ in range(4):
            expected_conway = _conway_ref_step(expected_conway, w, h)

        buf_def_a, buf_def_b = array("q", state), array("q", [0]) * (w * h)
        buf_v7_a, buf_v7_b = array("q", state), array("q", [0]) * (w * h)
        for _ in range(4):
            assert conway_def.execute(buf_def_a, w, h, buf_def_b).status == 0
            assert conway_v7.execute(buf_v7_a, w, h, buf_v7_b).status == 0
            buf_def_a, buf_def_b = buf_def_b, buf_def_a
            buf_v7_a, buf_v7_b = buf_v7_b, buf_v7_a
        assert list(buf_v7_a) == expected_conway
        assert list(buf_def_a) == expected_conway

        stencil_def = rt_default.prepare_kernel(stencil_src, "stencil5point_step")
        stencil_v7 = rt_v7.prepare_kernel(stencil_src, "stencil5point_step")
        s0 = [(i * 31 + 7) % 256 for i in range(w * h)]
        exp_stencil = _stencil_ref_step(_stencil_ref_step(s0, w, h), w, h)

        sa_def, sb_def = array("q", s0), array("q", [0]) * (w * h)
        sa_v7, sb_v7 = array("q", s0), array("q", [0]) * (w * h)
        for _ in range(2):
            assert stencil_def.execute(sa_def, w, h, sb_def).status == 0
            assert stencil_v7.execute(sa_v7, w, h, sb_v7).status == 0
            sa_def, sb_def = sb_def, sa_def
            sa_v7, sb_v7 = sb_v7, sa_v7
        assert list(sa_v7) == exp_stencil
        assert list(sa_def) == exp_stencil

        trap_kernel = rt_trap.prepare_kernel(conway_src, "conway_step")
        with pytest.raises(KernelTrapError):
            trap_kernel.execute(array("q", state), w, h, array("q", [0]) * (w * h))
    finally:
        rt_default.close()
        rt_v7.close()
        rt_trap.close()


@pytest.mark.skipif(not IS_NATIVE_LINUX_X86, reason="S3 Compute native tests require Linux x86-64")
def test_cyclic_loop_hybrid_matches_per_instruction_at_exact_budget_boundary() -> None:
    source = (ROOT / "examples/compute/cyclic_ternary.s3").read_text(encoding="utf-8")
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == (
        "0c8caefb67d197141a8d6637ba4bda45c79a67b8ff9eb1c8d911c7a2cba8940a"
    )

    width, height = 64, 40
    state = [(index * 5 + 1) % 3 for index in range(width * height)]
    expected = _cyclic_ternary_ref_step(state, width, height)
    # The differential sweep measured this boundary for the source SHA above.
    limits = (1_550_654, 1_550_655, 1_550_656)
    modes = (("per-instruction", None), ("loop-hybrid", "loop-hybrid"))
    outcomes: dict[str, dict[int, dict[str, object]]] = {
        name: {} for name, _ in modes
    }

    for mode_name, budget_mode in modes:
        for limit in limits:
            runtime = S3ComputeRuntime(
                backend="native",
                optimization="O1",
                max_instructions=limit,
                instruction_budget_mode=budget_mode,
                selective_hp_cost_model=False,
            )
            try:
                kernel = runtime.prepare_kernel(source, "cyclic_ternary_step")
                output = array("q", [0]) * (width * height)
                try:
                    result = kernel.execute(array("q", state), width, height, output)
                except KernelTrapError as error:
                    outcomes[mode_name][limit] = {
                        "kind": "trap",
                        "status": error.status,
                        "message": str(error),
                        "output": list(output),
                    }
                else:
                    outcomes[mode_name][limit] = {
                        "kind": "success",
                        "status": result.status,
                        "message": None,
                        "output": list(output),
                    }
            finally:
                runtime.close()

    baseline = outcomes["per-instruction"]
    hybrid = outcomes["loop-hybrid"]
    for limit in limits:
        assert hybrid[limit] == baseline[limit]
        if limit == 1_550_654:
            assert baseline[limit]["kind"] == "trap"
            assert baseline[limit]["status"] == 1
            assert baseline[limit]["message"] == (
                "native S3 kernel trapped (bounds, frame, instruction, or runtime check)"
            )
        else:
            assert baseline[limit]["kind"] == "success"
            assert baseline[limit]["status"] == 0
            assert baseline[limit]["output"] == expected


@pytest.mark.skipif(not IS_NATIVE_LINUX_X86, reason="GF(2) native library requires Linux x86-64")
def test_v7_gf2_and_hashlife_v3_and_gpu_cpu_fallback() -> None:
    gf2 = get_s3_gf2_library()
    init = [1 if (i % 7 == 0 or i == 19) else 0 for i in range(64)]
    for rule in (90, 150):
        fast = gf2.run_gf2_circulant_fast_forward(init, rule=rule, steps=200)
        conv = gf2.run_gf2_conventional_ca(init, rule=rule, steps=200)
        assert list(fast.final_state) == list(conv.final_state)
        assert fast.accelerated is True

    # Structured gliders accelerate via Hashlife V3 and route via CPU fallback when no GPU exists
    gliders = array("q", [0]) * (32 * 32)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        gliders[(4 + dr) * 32 + (4 + dc)] = 1

    def _cpu_ca():
        return run_hashlife_v3_finite_grid(gliders, 32, 32, 64, rule="conway", engine=HashlifeV3Engine("conway"))

    fallback = execute_with_cpu_fallback(
        device_info=None,
        op_kind="cellular_automata",
        num_elements=32 * 32,
        steps=64,
        gpu_fn=lambda: None,
        cpu_fallback_fn=_cpu_ca,
    )
    assert fallback.actual_backend == "cpu"
    assert fallback.fallback_used is True
    assert fallback.contract.gpu_device_available is False
    assert fallback.contract.reason == "no_physical_gpu_device"
    assert fallback.value.accelerated is True
