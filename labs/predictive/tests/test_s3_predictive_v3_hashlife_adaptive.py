from __future__ import annotations

from array import array

from labs.predictive.predictive_compute_v2 import predictive_execute
from labs.predictive.predictive_hashlife_v2 import (
    HashlifeV2Engine,
    HashlifeV3Engine,
    run_hashlife_v2_finite_grid,
    run_hashlife_v3_finite_grid,
)
from labs.predictive.predictive_native import get_native_predictive_library


def _make_r_pentomino(width: int, height: int) -> array:
    grid = array("q", [0]) * (width * height)
    r0, c0 = height // 2, width // 2
    for dr, dc in ((0, 1), (0, 2), (1, 0), (1, 1), (2, 1)):
        grid[(r0 + dr) * width + (c0 + dc)] = 1
    return grid


def _make_tiled_gliders(width: int, height: int) -> array:
    grid = array("q", [0]) * (width * height)
    for br in range(4, height - 20, 32):
        for bc in range(4, width - 20, 32):
            for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
                grid[(br + dr) * width + (bc + dc)] = 1
    return grid


def _pack_u64(bits: array) -> array:
    nwords = (len(bits) + 63) // 64
    words = array("Q", [0]) * nwords
    for i, b in enumerate(bits):
        if b & 1:
            words[i >> 6] |= 1 << (i & 63)
    return words


def _unpack_u64(words: array, n: int) -> list[int]:
    return [((words[i >> 6] >> (i & 63)) & 1) for i in range(n)]


def test_hashlife_v3_chaotic_rpentomino_aborts_and_matches_c11() -> None:
    native = get_native_predictive_library()

    for w, h, steps in ((64, 64, 500), (128, 128, 1103)):
        rpent = _make_r_pentomino(w, h)
        c11_expected, _ = native.run_conventional_ca("conway", rpent, w, h, steps)

        v2_res = run_hashlife_v2_finite_grid(rpent, w, h, steps, rule="conway", engine=HashlifeV2Engine("conway"))
        v3_res = run_hashlife_v3_finite_grid(rpent, w, h, steps, rule="conway")

        assert list(v3_res.final_state) == list(c11_expected)
        assert v3_res.certificate.method_used == "hashlife_v3_chaotic_abort_c11_handoff"
        assert v3_res.fallback_reason == "CHAOTIC_NODE_MISS_EXPLOSION"
        assert v3_res.accelerated is False
        details = v3_res.certificate.details
        assert details["aborted_chaotic"] is True
        assert details["steps_accelerated"] + details["steps_c11_handoff"] == steps
        assert v3_res.steps_executed_conventionally == details["steps_c11_handoff"]
        # Must beat unconstrained V2 cleanly on chaotic R-pentomino
        assert v3_res.total_ns < v2_res.total_ns


def test_hashlife_v3_structured_gliders_never_abort_and_stay_accelerated() -> None:
    native = get_native_predictive_library()
    w, h, steps = 128, 128, 4096
    gliders = _make_tiled_gliders(w, h)

    v3_res = run_hashlife_v3_finite_grid(gliders, w, h, steps, rule="conway")
    assert v3_res.accelerated is True
    assert v3_res.steps_executed_conventionally == 0
    assert v3_res.certificate.method_used == "hashlife_v2_wall_aware"
    assert v3_res.certificate.details["aborted_chaotic"] is False
    assert v3_res.fallback_reason is None

    # Smaller structured check directly against C11 conventional and through predictive_execute
    g64 = _make_tiled_gliders(64, 64)
    c11_ref, _ = native.run_conventional_ca("conway", g64, 64, 64, 500)
    exec_res = predictive_execute("conway", ca_initial_state=g64, width=64, height=64, steps=500)
    assert list(exec_res.final_state) == list(c11_ref)
    assert exec_res.accelerated is True
    assert exec_res.certificate.details["aborted_chaotic"] is False

    # Chaotic R-pentomino through predictive_execute routes via V3 abort+handoff cleanly
    rp64 = _make_r_pentomino(64, 64)
    c11_rp, _ = native.run_conventional_ca("conway", rp64, 64, 64, 500)
    rp_exec = predictive_execute("conway", ca_initial_state=rp64, width=64, height=64, steps=500)
    assert list(rp_exec.final_state) == list(c11_rp)
    assert rp_exec.certificate.method_used == "hashlife_v3_chaotic_abort_c11_handoff"


def test_hashlife_v3_noop_and_small_max_nodes_checkpoint_handoff() -> None:
    native = get_native_predictive_library()
    g64 = _make_tiled_gliders(64, 64)

    noop = run_hashlife_v3_finite_grid(g64, 64, 64, 0, rule="conway")
    assert noop.steps_requested == 0
    assert list(noop.final_state) == list(g64)
    assert noop.certificate.method_used == "hashlife_v3_noop"

    # Tiny max_nodes triggers HashlifeCacheLimitExceeded mid-horizon and hands remaining steps to C11
    rp64 = _make_r_pentomino(64, 64)
    tiny_eng = HashlifeV3Engine(rule="conway", max_nodes=300, adaptive_abort=False)
    capped = run_hashlife_v3_finite_grid(rp64, 64, 64, 60, rule="conway", engine=tiny_eng)
    ref, _ = native.run_conventional_ca("conway", rp64, 64, 64, 60)
    assert list(capped.final_state) == list(ref)
    assert capped.certificate.method_used == "hashlife_v3_chaotic_abort_c11_handoff"
    assert capped.certificate.details["abort_reason"] == "HASHLIFE_CACHE_LIMIT_EXCEEDED"


def test_c11_resident_bitbuffer_workspace_reuse_and_parity() -> None:
    native = get_native_predictive_library()

    # Use a 64x64 glider lattice with steps=100 (or 16x16 cyclic)
    w, h = 16, 16
    n = w * h
    glider_16 = array("q", [0]) * n
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        glider_16[(2 + dr) * w + (2 + dc)] = 1

    # Prime workspace to ensure buffers >= 4096 cells, then confirm zero reallocations across warm calls
    prime_state = _make_tiled_gliders(64, 64)
    native.run_conventional_ca("conway", prime_state, 64, 64, 1)
    s0 = native.workspace_stats()
    alloc0 = s0["alloc_count"]
    warm0 = s0["warm_reuse_count"]

    for kind in ("conway", "highlife", "rule30", "rule110", "rule90"):
        kw, kh = (16, 16) if kind in ("conway", "highlife") else (64, 1)
        kn = kw * kh
        init = array("q", [0]) * kn
        if kind in ("conway", "highlife"):
            for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
                init[(2 + dr) * kw + (2 + dc)] = 1
        else:
            init[kw // 2] = 1

        ref_steps = 120 if kind in ("conway", "highlife") else 60
        expected, _ = native.run_conventional_ca(kind, init, kw, kh, ref_steps)
        res_unpacked = native.run_brent_ca(kind, init, kw, kh, ref_steps, discovery_step_budget=256)
        res_packed = native.run_brent_ca_packed(kind, _pack_u64(init), kw, kh, ref_steps, discovery_step_budget=256)

        assert list(res_unpacked.final_state) == list(expected)
        assert _unpack_u64(res_packed.final_state, kn) == list(expected)

    # Non-binary 3-state CA continues to work accurately via resident workspace
    ct_init = array("q", [i % 3 for i in range(64)])
    ct_expected, _ = native.run_conventional_ca("cyclic_ternary", ct_init, 64, 1, 200)
    ct_brent = native.run_brent_ca("cyclic_ternary", ct_init, 64, 1, 200, discovery_step_budget=512)
    assert list(ct_brent.final_state) == list(ct_expected)

    # Zero-step and budget=0 edge cases
    z_res = native.run_brent_ca("conway", glider_16, w, h, 0)
    assert list(z_res.final_state) == list(glider_16)
    assert z_res.fallback_reason == "ZERO_STEPS"
    b0_res = native.run_brent_ca("conway", glider_16, w, h, 15, discovery_step_budget=0)
    conv_15, _ = native.run_conventional_ca("conway", glider_16, w, h, 15)
    assert list(b0_res.final_state) == list(conv_15)

    s1 = native.workspace_stats()
    assert s1["alloc_count"] == alloc0
    assert s1["warm_reuse_count"] >= warm0 + 15
