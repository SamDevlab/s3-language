"""Hashlife V2 Wall-Aware / Masked Domain Prototype for Finite WxH Conway & HighLife Grids.

Solves V1's finite-boundary restriction via exact boundary-clipping domain
signatures keyed alongside canonical quadtree nodes, ensuring cells outside
[0, H) x [0, W) remain absorbingly dead (0) at EVERY power-of-2 substep and
border tiles NEVER pollute unbounded/interior Hashlife caches.
"""

from __future__ import annotations

import sys
import time
from array import array
from typing import Any, Callable, Sequence

from labs.predictive.predictive_compute import (
    HashlifeCacheLimitExceeded,
    HashlifeEngine,
    PredictiveCertificate,
    PredictiveExecutionResult,
    _HLNode,
)

DomainSig = tuple[int | None, int | None, int | None, int | None]
INTERIOR_DOMAIN: DomainSig = (None, None, None, None)


class HashlifeV2Engine(HashlifeEngine):
    """Wall-aware Hashlife V2 extending HashlifeEngine with domain-isolated memoization."""

    def __init__(self, rule: str = "conway", *, max_nodes: int | None = 500_000) -> None:
        super().__init__(rule=rule, max_nodes=max_nodes)
        # Key: (id(node), step_log2, top_clip, bot_clip, left_clip, right_clip)
        self._wall_cache: dict[tuple[int, int, int | None, int | None, int | None, int | None], _HLNode] = {}
        self.wall_cache_hits = 0
        self.wall_cache_misses = 0

    def clear_caches(self) -> None:
        super().clear_caches()
        self._wall_cache.clear()
        self.wall_cache_hits = 0
        self.wall_cache_misses = 0

    def telemetry(self) -> dict[str, int]:
        base = super().telemetry()
        wall_entries = len(self._wall_cache)
        base["wall_cache_entries"] = wall_entries
        base["wall_cache_hits"] = self.wall_cache_hits
        base["wall_cache_misses"] = self.wall_cache_misses
        base["estimated_memory_bytes"] += sys.getsizeof(self._wall_cache) + wall_entries * 80
        return base

    @staticmethod
    def _domain_sig(r0: int, c0: int, size: int, height: int, width: int) -> DomainSig | None:
        """Return None if completely outside [0, height) x [0, width), else bounded DomainSig."""
        if r0 + size <= 0 or r0 >= height or c0 + size <= 0 or c0 >= width:
            return None
        top_clip = None if r0 >= 0 else -r0
        bot_clip = None if r0 + size <= height else height - r0
        left_clip = None if c0 >= 0 else -c0
        right_clip = None if c0 + size <= width else width - c0
        return (top_clip, bot_clip, left_clip, right_clip)

    def _base_step_bounded(self, node: _HLNode, r0: int, c0: int, height: int, width: int) -> _HLNode:
        assert node.level == 2
        nw, ne, sw, se = node.nw, node.ne, node.sw, node.se
        g00, g01, g02, g03 = nw.nw, nw.ne, ne.nw, ne.ne
        g10, g11, g12, g13 = nw.sw, nw.se, ne.sw, ne.se
        g20, g21, g22, g23 = sw.nw, sw.ne, se.nw, se.ne
        g30, g31, g32, g33 = sw.sw, sw.se, se.sw, se.se

        def _cell(dr: int, dc: int, center: int, nsum: int) -> int:
            rr, cc = r0 + dr, c0 + dc
            if not (0 <= rr < height and 0 <= cc < width):
                return 0
            return self._life_cell(center, nsum)

        c11 = _cell(1, 1, g11, g00 + g01 + g02 + g10 + g12 + g20 + g21 + g22)
        c12 = _cell(1, 2, g12, g01 + g02 + g03 + g11 + g13 + g21 + g22 + g23)
        c21 = _cell(2, 1, g21, g10 + g11 + g12 + g20 + g22 + g30 + g31 + g32)
        c22 = _cell(2, 2, g22, g11 + g12 + g13 + g21 + g23 + g31 + g32 + g33)
        return self.join(c11, c12, c21, c22)

    def evolve_bounded(
        self,
        node: _HLNode,
        step_log2: int,
        r0: int,
        c0: int,
        height: int,
        width: int,
    ) -> _HLNode:
        """Advance central (level-1) tile by 2**step_log2 steps under absorbing [0,H)x[0,W) walls."""
        assert 0 <= step_log2 <= node.level - 2
        if node.population == 0:
            return self.empty(node.level - 1)

        size = 1 << node.level
        sig = self._domain_sig(r0, c0, size, height, width)
        if sig is None:
            return self.empty(node.level - 1)

        # Strictly interior tiles share canonical Hashlife cache with zero overhead!
        if sig == INTERIOR_DOMAIN:
            return self.evolve(node, step_log2)

        # Check whether centered output itself is wholly outside [0, H) x [0, W)
        quarter = 1 << (node.level - 2)
        out_sig = self._domain_sig(r0 + quarter, c0 + quarter, 1 << (node.level - 1), height, width)
        if out_sig is None:
            return self.empty(node.level - 1)

        cache_key = (id(node), step_log2, sig[0], sig[1], sig[2], sig[3])
        cached = self._wall_cache.get(cache_key)
        if cached is not None:
            self.wall_cache_hits += 1
            return cached
        self.wall_cache_misses += 1

        if node.level == 2:
            res = self._base_step_bounded(node, r0, c0, height, width)
            self._wall_cache[cache_key] = res
            return res

        # 9 overlapping (level - 1) subnodes at exact top-left coordinates (r0 + dy*quarter, c0 + dx*quarter)
        n00 = node.nw
        n01 = self.join(node.nw.ne, node.ne.nw, node.nw.se, node.ne.sw)
        n02 = node.ne
        n10 = self.join(node.nw.sw, node.nw.se, node.sw.nw, node.sw.ne)
        n11 = self._centered_sub(node)
        n12 = self.join(node.ne.sw, node.ne.se, node.se.nw, node.se.ne)
        n20 = node.sw
        n21 = self.join(node.sw.ne, node.se.nw, node.sw.se, node.se.sw)
        n22 = node.se

        q = quarter
        q_half = 1 << (node.level - 3)
        if step_log2 == node.level - 2:
            half_log2 = node.level - 3
            s00 = self.evolve_bounded(n00, half_log2, r0, c0, height, width)
            s01 = self.evolve_bounded(n01, half_log2, r0, c0 + q, height, width)
            s02 = self.evolve_bounded(n02, half_log2, r0, c0 + 2 * q, height, width)
            s10 = self.evolve_bounded(n10, half_log2, r0 + q, c0, height, width)
            s11 = self.evolve_bounded(n11, half_log2, r0 + q, c0 + q, height, width)
            s12 = self.evolve_bounded(n12, half_log2, r0 + q, c0 + 2 * q, height, width)
            s20 = self.evolve_bounded(n20, half_log2, r0 + 2 * q, c0, height, width)
            s21 = self.evolve_bounded(n21, half_log2, r0 + 2 * q, c0 + q, height, width)
            s22 = self.evolve_bounded(n22, half_log2, r0 + 2 * q, c0 + 2 * q, height, width)

            res = self.join(
                self.evolve_bounded(self.join(s00, s01, s10, s11), half_log2, r0 + q_half, c0 + q_half, height, width),
                self.evolve_bounded(self.join(s01, s02, s11, s12), half_log2, r0 + q_half, c0 + 3 * q_half, height, width),
                self.evolve_bounded(self.join(s10, s11, s20, s21), half_log2, r0 + 3 * q_half, c0 + q_half, height, width),
                self.evolve_bounded(self.join(s11, s12, s21, s22), half_log2, r0 + 3 * q_half, c0 + 3 * q_half, height, width),
            )
        else:
            s00 = self.evolve_bounded(n00, step_log2, r0, c0, height, width)
            s01 = self.evolve_bounded(n01, step_log2, r0, c0 + q, height, width)
            s02 = self.evolve_bounded(n02, step_log2, r0, c0 + 2 * q, height, width)
            s10 = self.evolve_bounded(n10, step_log2, r0 + q, c0, height, width)
            s11 = self.evolve_bounded(n11, step_log2, r0 + q, c0 + q, height, width)
            s12 = self.evolve_bounded(n12, step_log2, r0 + q, c0 + 2 * q, height, width)
            s20 = self.evolve_bounded(n20, step_log2, r0 + 2 * q, c0, height, width)
            s21 = self.evolve_bounded(n21, step_log2, r0 + 2 * q, c0 + q, height, width)
            s22 = self.evolve_bounded(n22, step_log2, r0 + 2 * q, c0 + 2 * q, height, width)
            res = self.join(
                self._centered_sub(self.join(s00, s01, s10, s11)),
                self._centered_sub(self.join(s01, s02, s11, s12)),
                self._centered_sub(self.join(s10, s11, s20, s21)),
                self._centered_sub(self.join(s11, s12, s21, s22)),
            )
        self._wall_cache[cache_key] = res
        return res

    def advance_bounded(
        self,
        live_coords: set[tuple[int, int]],
        width: int,
        height: int,
        steps: int,
    ) -> set[tuple[int, int]]:
        """Advance a finite [0, height) x [0, width) pattern with absorbing walls."""
        if steps < 0:
            raise ValueError("steps must be non-negative")
        bounded_coords = {(r, c) for (r, c) in live_coords if 0 <= r < height and 0 <= c < width}
        if steps == 0 or not bounded_coords:
            return bounded_coords if steps == 0 else set()

        # Root size 2^level must cover [0, height) x [0, width) cleanly at (0, 0)
        level = 2
        while (1 << level) < max(width, height):
            level += 1
        root = self._build_from_coords(bounded_coords, 0, 0, level)
        cur_r, cur_c = 0, 0

        remaining = steps
        while remaining > 0:
            bit = (remaining & -remaining).bit_length() - 1
            while bit > root.level - 2:
                e = self.empty(root.level - 1)
                root = self.join(
                    self.join(e, e, e, root.nw),
                    self.join(e, e, root.ne, e),
                    self.join(e, root.sw, e, e),
                    self.join(root.se, e, e, e),
                )
                cur_r -= 1 << (root.level - 2)
                cur_c -= 1 << (root.level - 2)

            # One padding ring so central output covers [cur_r, cur_r + 2^(L-1))
            e = self.empty(root.level - 1)
            root = self.join(
                self.join(e, e, e, root.nw),
                self.join(e, e, root.ne, e),
                self.join(e, root.sw, e, e),
                self.join(root.se, e, e, e),
            )
            cur_r -= 1 << (root.level - 2)
            cur_c -= 1 << (root.level - 2)

            root = self.evolve_bounded(root, bit, cur_r, cur_c, height, width)
            cur_r += 1 << (root.level - 1)
            cur_c += 1 << (root.level - 1)
            remaining -= 1 << bit

        out: set[tuple[int, int]] = set()
        self._extract_coords(root, cur_r, cur_c, out)
        return {(r, c) for (r, c) in out if 0 <= r < height and 0 <= c < width}


def run_hashlife_v2_finite_grid(
    initial_state: Sequence[int] | array,
    width: int,
    height: int,
    steps: int,
    *,
    rule: str = "conway",
    engine: HashlifeV2Engine | None = None,
    fallback_step_fn: Callable[[array], array] | None = None,
    max_nodes: int | None = 500_000,
) -> PredictiveExecutionResult:
    """Run wall-aware Hashlife V2 on an arbitrary finite WxH grid (even near/at boundaries!)."""
    t0 = time.perf_counter_ns()
    if steps < 0:
        raise ValueError("steps must be non-negative")
    warm = engine is not None
    hl = engine if engine is not None else HashlifeV2Engine(rule=rule, max_nodes=max_nodes)
    live_coords = {(idx // width, idx % width) for idx, v in enumerate(initial_state) if v != 0}
    try:
        out_coords = hl.advance_bounded(live_coords, width, height, steps)
    except HashlifeCacheLimitExceeded:
        if fallback_step_fn is None:
            raise
        cur = array("q", initial_state)
        for _ in range(steps):
            nxt = fallback_step_fn(cur)
            cur = nxt[:] if isinstance(nxt, array) and nxt.typecode == "q" else array("q", nxt)
        t_end = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=cur,
            steps_requested=steps,
            steps_executed_conventionally=steps,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis="Hashlife V2 cache budget exceeded; fell back safely",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={**hl.telemetry(), "warm_cache": warm},
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=t_end - t0,
            total_ns=t_end - t0,
            fallback_reason="HASHLIFE_CACHE_LIMIT_EXCEEDED",
        )

    out = array("q", [0]) * (width * height)
    for r, c in out_coords:
        out[r * width + c] = 1
    t_end = time.perf_counter_ns()
    return PredictiveExecutionResult(
        final_state=out,
        steps_requested=steps,
        steps_executed_conventionally=0,
        accelerated=steps > 0,
        certificate=PredictiveCertificate(
            method_used="hashlife_v2_wall_aware",
            known_literature_basis="Gosper (1984) Hashlife extended with absorbing-wall domain signatures",
            soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
            details={
                "rule": rule,
                "width": width,
                "height": height,
                "warm_cache": warm,
                "assumptions": ["Grid follows outer-totalistic Conway/HighLife transition with zero-padded out-of-bounds cells"],
                **hl.telemetry(),
            },
        ),
        discovery_ns=0,
        verification_ns=0,
        execution_ns=t_end - t0,
        total_ns=t_end - t0,
        fallback_reason=None,
    )


class HashlifeChaoticAbort(RuntimeError):
    """Raised when Hashlife miss/node growth indicates chaotic expansion."""

    def __init__(
        self,
        reason: str,
        *,
        aborted_at_step: int,
        remaining_steps: int,
        nodes_created: int,
        misses: int,
        hits: int,
        elapsed_ns: int,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.aborted_at_step = aborted_at_step
        self.remaining_steps = remaining_steps
        self.nodes_created = nodes_created
        self.misses = misses
        self.hits = hits
        self.elapsed_ns = elapsed_ns


class HashlifeV3Engine(HashlifeV2Engine):
    """Bounded Hashlife engine with adaptive chaotic node/miss-explosion abort."""

    def __init__(
        self,
        rule: str = "conway",
        *,
        max_nodes: int | None = 500_000,
        adaptive_abort: bool = True,
        min_abort_misses: int = 1600,
        min_abort_nodes: int = 1200,
        c11_cutoff_frac: float = 0.12,
    ) -> None:
        super().__init__(rule=rule, max_nodes=max_nodes)
        self.adaptive_abort = adaptive_abort
        self.min_abort_misses = min_abort_misses
        self.min_abort_nodes = min_abort_nodes
        self.c11_cutoff_frac = c11_cutoff_frac
        self._v3_active = False
        self._v3_top_depth = 0
        self._v3_total_steps = 0
        self._v3_steps_done = 0
        self._v3_width = 0
        self._v3_height = 0
        self._v3_start_nodes = 0
        self._v3_start_misses = 0
        self._v3_start_hits = 0
        self._v3_start_ns = 0
        self._v3_ckpt_node: _HLNode | None = None
        self._v3_ckpt_r = 0
        self._v3_ckpt_c = 0

    def _maybe_abort_chaotic(self) -> None:
        if not self._v3_active or not self.adaptive_abort:
            return
        total_misses = self.cache_misses + self.wall_cache_misses
        misses_in_run = total_misses - self._v3_start_misses
        if misses_in_run < self.min_abort_misses or (misses_in_run & 0xFF) != 0:
            return
        nodes_gained = len(self._intern) - self._v3_start_nodes
        if nodes_gained < self.min_abort_nodes:
            return
        hits_in_run = (self.cache_hits + self.wall_cache_hits) - self._v3_start_hits
        hit_ratio = hits_in_run / max(1, hits_in_run + misses_in_run)
        remaining = max(0, self._v3_total_steps - self._v3_steps_done)
        # ~12 ns/cell-step compiled C11 -O3 baseline (1.2e-5 ms/cell-step)
        est_c11_remaining_ms = remaining * self._v3_width * self._v3_height * 1.2e-5
        elapsed_ns = time.perf_counter_ns() - self._v3_start_ns
        elapsed_ms = elapsed_ns / 1_000_000.0
        base_cutoff = max(2.0 if hit_ratio < 0.25 else 8.0, self.c11_cutoff_frac * est_c11_remaining_ms)
        cutoff_ms = min(8.0, base_cutoff) if hit_ratio < 0.20 else max(8.0, base_cutoff)
        if elapsed_ms >= cutoff_ms:
            raise HashlifeChaoticAbort(
                "CHAOTIC_NODE_MISS_EXPLOSION",
                aborted_at_step=self._v3_steps_done,
                remaining_steps=remaining,
                nodes_created=nodes_gained,
                misses=misses_in_run,
                hits=hits_in_run,
                elapsed_ns=elapsed_ns,
            )

    def evolve(self, node: _HLNode, step_log2: int) -> _HLNode:
        self._maybe_abort_chaotic()
        return super().evolve(node, step_log2)

    def evolve_bounded(
        self,
        node: _HLNode,
        step_log2: int,
        r0: int,
        c0: int,
        height: int,
        width: int,
    ) -> _HLNode:
        is_top = self._v3_active and self._v3_top_depth == 0
        if is_top:
            self._v3_ckpt_node = node
            self._v3_ckpt_r = r0
            self._v3_ckpt_c = c0
        self._maybe_abort_chaotic()
        self._v3_top_depth += 1
        try:
            res = super().evolve_bounded(node, step_log2, r0, c0, height, width)
        finally:
            self._v3_top_depth -= 1
        if is_top:
            self._v3_steps_done += 1 << step_log2
        return res


def _assess_initial_chaotic_risk(
    live_coords: set[tuple[int, int]],
    width: int,
    height: int,
    steps: int,
) -> str | None:
    """Fast O(|live|) pre-filter detecting dense high-entropy patterns unsuitable for cold Hashlife."""
    cells = max(1, width * height)
    if cells < 1024 or steps > 4096:
        return None
    fill_ratio = len(live_coords) / cells
    if fill_ratio < 0.16:
        return None
    tiles: dict[tuple[int, int], int] = {}
    for r, c in live_coords:
        key = (r >> 2, c >> 2)
        tiles[key] = tiles.get(key, 0) | (1 << (((r & 3) << 2) | (c & 3)))
    n_tiles = len(tiles)
    if n_tiles >= 24 and (len(set(tiles.values())) / n_tiles) >= 0.70:
        return "CHAOTIC_PREFILTER_DENSE_ENTROPY"
    return None


def run_hashlife_v3_finite_grid(
    initial_state: Sequence[int] | array,
    width: int,
    height: int,
    steps: int,
    *,
    rule: str = "conway",
    engine: HashlifeV3Engine | None = None,
    fallback_step_fn: Callable[[array], array] | None = None,
    max_nodes: int | None = 500_000,
    adaptive_abort: bool = True,
    min_abort_misses: int = 1600,
    min_abort_nodes: int = 1200,
    c11_cutoff_frac: float = 0.12,
) -> PredictiveExecutionResult:
    """Run Hashlife V3 with chaotic miss/node explosion abort and C11 handoff."""
    import time as _time
    from labs.predictive.predictive_native import get_native_predictive_library

    t0 = _time.perf_counter_ns()
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps == 0:
        t_end = _time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=array("q", initial_state),
            steps_requested=0,
            steps_executed_conventionally=0,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="hashlife_v3_noop",
                known_literature_basis="Hashlife V3 (steps == 0)",
                soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
                details={"rule": rule, "width": width, "height": height, "aborted_chaotic": False},
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=t_end - t0,
            total_ns=t_end - t0,
            fallback_reason=None,
        )

    hl = engine if engine is not None else HashlifeV3Engine(
        rule=rule,
        max_nodes=max_nodes,
        adaptive_abort=adaptive_abort,
        min_abort_misses=min_abort_misses,
        min_abort_nodes=min_abort_nodes,
        c11_cutoff_frac=c11_cutoff_frac,
    )
    start_nodes = len(hl._intern)
    start_misses = hl.cache_misses + hl.wall_cache_misses
    start_hits = hl.cache_hits + hl.wall_cache_hits

    hl._v3_active = True
    hl._v3_top_depth = 0
    hl._v3_total_steps = steps
    hl._v3_steps_done = 0
    hl._v3_width = width
    hl._v3_height = height
    hl._v3_start_nodes = start_nodes
    hl._v3_start_misses = start_misses
    hl._v3_start_hits = start_hits
    hl._v3_start_ns = t0
    hl._v3_ckpt_node = None
    hl._v3_ckpt_r = 0
    hl._v3_ckpt_c = 0

    live_coords = {(idx // width, idx % width) for idx, v in enumerate(initial_state) if v != 0}
    if engine is None and adaptive_abort:
        prefilter_reason = _assess_initial_chaotic_risk(live_coords, width, height, steps)
        if prefilter_reason is not None:
            t_pre = _time.perf_counter_ns()
            if fallback_step_fn is not None:
                cur = array("q", initial_state)
                for _ in range(steps):
                    cur = fallback_step_fn(cur)
                final_state = cur
                c11_kernel_ns = 0
            else:
                final_state, c11_kernel_ns = get_native_predictive_library().run_conventional_ca(
                    rule, initial_state, width, height, steps
                )
            t_end = _time.perf_counter_ns()
            return PredictiveExecutionResult(
                final_state=final_state,
                steps_requested=steps,
                steps_executed_conventionally=steps,
                accelerated=False,
                certificate=PredictiveCertificate(
                    method_used="hashlife_v3_chaotic_abort_c11_handoff",
                    known_literature_basis="Adaptive Hashlife V4 high-entropy pre-filter + compiled C11 -O3 finite-grid handoff",
                    soundness_class="CONVENTIONAL_FALLBACK",
                    details={
                        "rule": rule,
                        "width": width,
                        "height": height,
                        "aborted_chaotic": True,
                        "prefiltered": True,
                        "abort_reason": prefilter_reason,
                        "aborted_at_step": 0,
                        "steps_accelerated": 0,
                        "steps_c11_handoff": steps,
                        "nodes_created": 0,
                        "misses": 0,
                        "hits": 0,
                        "c11_kernel_ns": c11_kernel_ns,
                    },
                ),
                discovery_ns=t_pre - t0,
                verification_ns=0,
                execution_ns=t_end - t_pre,
                total_ns=t_end - t0,
                fallback_reason=prefilter_reason,
            )
    try:
        out_coords = hl.advance_bounded(live_coords, width, height, steps)
    except (HashlifeChaoticAbort, HashlifeCacheLimitExceeded) as exc:
        hl._v3_active = False
        t_abort = _time.perf_counter_ns()
        steps_accelerated = hl._v3_steps_done
        if hl._v3_ckpt_node is not None and steps_accelerated > 0:
            ckpt_coords: set[tuple[int, int]] = set()
            hl._extract_coords(hl._v3_ckpt_node, hl._v3_ckpt_r, hl._v3_ckpt_c, ckpt_coords)
            ckpt_state = array("q", b"\x00" * (width * height * 8))
            for r, c in ckpt_coords:
                if 0 <= r < height and 0 <= c < width:
                    ckpt_state[r * width + c] = 1
        else:
            steps_accelerated = 0
            ckpt_state = array("q", initial_state)

        remaining_steps = steps - steps_accelerated
        c11_kernel_ns = 0
        if fallback_step_fn is not None:
            cur = ckpt_state
            for _ in range(remaining_steps):
                cur = fallback_step_fn(cur)
            final_state = cur
        else:
            final_state, c11_kernel_ns = get_native_predictive_library().run_conventional_ca(
                rule, ckpt_state, width, height, remaining_steps
            )
        t_end = _time.perf_counter_ns()
        is_chaotic = isinstance(exc, HashlifeChaoticAbort)
        reason = exc.reason if is_chaotic else "HASHLIFE_CACHE_LIMIT_EXCEEDED"
        nodes_gained = len(hl._intern) - start_nodes
        misses_in_run = (hl.cache_misses + hl.wall_cache_misses) - start_misses
        hits_in_run = (hl.cache_hits + hl.wall_cache_hits) - start_hits
        return PredictiveExecutionResult(
            final_state=final_state,
            steps_requested=steps,
            steps_executed_conventionally=remaining_steps,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="hashlife_v3_chaotic_abort_c11_handoff",
                known_literature_basis="Adaptive Hashlife V3 chaotic abort + compiled C11 -O3 finite-grid handoff",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={
                    "rule": rule,
                    "width": width,
                    "height": height,
                    "aborted_chaotic": is_chaotic,
                    "abort_reason": reason,
                    "aborted_at_step": steps_accelerated,
                    "steps_accelerated": steps_accelerated,
                    "steps_c11_handoff": remaining_steps,
                    "nodes_created": nodes_gained,
                    "misses": misses_in_run,
                    "hits": hits_in_run,
                    "c11_kernel_ns": c11_kernel_ns,
                },
            ),
            discovery_ns=t_abort - t0,
            verification_ns=0,
            execution_ns=t_end - t_abort,
            total_ns=t_end - t0,
            fallback_reason=reason,
        )
    finally:
        hl._v3_active = False

    out = array("q", b"\x00" * (width * height * 8))
    for r, c in out_coords:
        out[r * width + c] = 1
    t_end = _time.perf_counter_ns()
    misses_in_run = (hl.cache_misses + hl.wall_cache_misses) - start_misses
    hits_in_run = (hl.cache_hits + hl.wall_cache_hits) - start_hits
    nodes_gained = len(hl._intern) - start_nodes
    stats = hl.telemetry()
    stats["aborted_chaotic"] = False
    stats["nodes_created"] = nodes_gained
    stats["run_misses"] = misses_in_run
    stats["run_hits"] = hits_in_run
    return PredictiveExecutionResult(
        final_state=out,
        steps_requested=steps,
        steps_executed_conventionally=0,
        accelerated=True,
        certificate=PredictiveCertificate(
            method_used="hashlife_v2_wall_aware",
            known_literature_basis="Gosper (1984) Hashlife extended with absorbing-wall domain signatures + V3 abort monitor",
            soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
            details={
                "rule": rule,
                "width": width,
                "height": height,
                **stats,
            },
        ),
        discovery_ns=0,
        verification_ns=0,
        execution_ns=t_end - t0,
        total_ns=t_end - t0,
        fallback_reason=None,
    )


