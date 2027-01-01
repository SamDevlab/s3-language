"""Wave 7 tests: Hashlife V2 finite-boundary wall-aware parity across corners, edges, gliders, & warm cache."""

from __future__ import annotations

import random

from labs.predictive.predictive_hashlife_v2 import HashlifeV2Engine, run_hashlife_v2_finite_grid
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit


def _conway_highlife_ref(state: list[int], w: int, h: int, steps: int, *, rule: str) -> list[int]:
    birth = {3} if rule == "conway" else {3, 6}
    cur = list(state)
    for _ in range(steps):
        nxt = [0] * (w * h)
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
                            nbrs += cur[rr * w + cc]
                if cur[r * w + c]:
                    nxt[r * w + c] = 1 if nbrs in (2, 3) else 0
                else:
                    nxt[r * w + c] = 1 if nbrs in birth else 0
        cur = nxt
    return cur


def test_hashlife_v2_wall_clipping_glider_corners_and_edges() -> None:
    # 1. Glider crashing directly into the bottom-right finite 10x10 wall across T=0..35
    w, h = 10, 10
    glider = [0] * (w * h)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        glider[(5 + dr) * w + (5 + dc)] = 1

    hl = HashlifeV2Engine(rule="conway")
    for steps in (0, 1, 2, 4, 8, 12, 15, 20, 35):
        res = run_hashlife_v2_finite_grid(glider, w, h, steps, rule="conway", engine=hl)
        expected = _conway_highlife_ref(glider, w, h, steps, rule="conway")
        assert list(res.final_state) == expected, f"Mismatch at wall collision step={steps}"
        assert res.certificate.method_used == "hashlife_v2_wall_aware"

    # 2. Live 2x2 block + blinkers right on all 4 corners and boundaries (9x11 rectangular non-power-of-2 grid!)
    w_r, h_r = 11, 9
    edge_grid = [0] * (w_r * h_r)
    # Top-left corner block + top-edge vertical blinker (would ghost-birth at row -1 if unbounded!)
    for (r, c) in [(0, 0), (0, 1), (1, 0), (1, 1), (0, 4), (0, 5), (0, 6), (8, 8), (8, 9), (8, 10)]:
        edge_grid[r * w_r + c] = 1

    for rule in ("conway", "highlife"):
        for steps in (1, 2, 3, 5, 10, 17):
            res = run_hashlife_v2_finite_grid(edge_grid, w_r, h_r, steps, rule=rule)
            expected = _conway_highlife_ref(edge_grid, w_r, h_r, steps, rule=rule)
            assert list(res.final_state) == expected, f"Corner/edge mismatch rule={rule} steps={steps}"


def test_hashlife_v2_random_grids_interior_isolation_and_s3_parity() -> None:
    # Random dense finite 16x16 grids touching borders (zero light-cone padding!)
    rng = random.Random(123456)
    w, h = 16, 16
    for rule in ("conway", "highlife"):
        hl = HashlifeV2Engine(rule=rule)
        for trial in range(6):
            grid = [1 if rng.random() < 0.4 else 0 for _ in range(w * h)]
            for steps in (1, 3, 7, 16):
                res = run_hashlife_v2_finite_grid(grid, w, h, steps, rule=rule, engine=hl)
                expected = _conway_highlife_ref(grid, w, h, steps, rule=rule)
                assert list(res.final_state) == expected, f"Random grid mismatch rule={rule} trial={trial} steps={steps}"
        tel = hl.telemetry()
        assert tel["wall_cache_entries"] > 0
        assert tel["estimated_memory_bytes"] > 0

    # Parity directly against compiled native S3 Compute toolkit (conway & highlife)
    toolkit = create_cellular_toolkit(backend="native")
    try:
        w2, h2 = 24, 24
        grid2 = [0] * (w2 * h2)
        for r in (0, 1, 2, 21, 22, 23):
            for c in range(w2):
                if (r + c) % 2 == 0:
                    grid2[r * w2 + c] = 1
        prep = toolkit.prepare("conway", w2, h2, grid2)
        s3_out = list(prep.run(12))
        hl_out = list(run_hashlife_v2_finite_grid(grid2, w2, h2, 12, rule="conway").final_state)
        assert hl_out == s3_out
    finally:
        toolkit.close()

