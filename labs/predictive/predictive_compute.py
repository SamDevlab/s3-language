"""Experimental S3 Predictive Compute V1 subsystem.

Investigates when extensive iterative computations can be replaced by
mathematically equivalent, exact, and faster transformations:
  1. Brent's deterministic finite-state cycle jumping (exact with byte equality).
  2. Gosper's Hashlife quadtree for 2D outer-totalistic binary CAs (Conway,
     HighLife), guarded by a strict light-cone interiority certificate when
     emulating finite-boundary S3 Compute grids.
  3. Exact integer linear/affine recurrence discovery + O(d^3 log T) binary
     matrix exponentiation, guarded by held-out verification tails and
     explicit separation between certified operators and empirical fits.

All accelerators are opt-in and never alter default S3 compiler or Compute V1
behavior. Whenever no provably sound transformation applies, execution falls
back to conventional step-by-step evaluation.
"""

from __future__ import annotations

import hashlib
import sys
import time
from array import array
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Sequence


@dataclass(frozen=True, slots=True)
class PredictiveCertificate:
    """Structured provenance for an exact predictive transformation or fallback."""

    method_used: str
    known_literature_basis: str
    soundness_class: str  # One of V3 CorrectnessClass tiers or "CONVENTIONAL_FALLBACK"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PredictiveExecutionResult:
    """Result of running a computation through Predictive Compute V1."""

    final_state: Any
    steps_requested: int
    steps_executed_conventionally: int
    accelerated: bool
    certificate: PredictiveCertificate
    discovery_ns: int
    verification_ns: int
    execution_ns: int
    total_ns: int
    fallback_reason: str | None = None


# ---------------------------------------------------------------------------
# 1. Exact Finite-State Cycle Jumping (Brent's Algorithm + Byte Verification)
# ---------------------------------------------------------------------------

def _canonical_i64_state_bytes(state: Sequence[int] | array) -> bytes:
    if isinstance(state, array) and state.typecode == "q":
        return state.tobytes()
    return array("q", state).tobytes()


def run_cycle_jump_brent(
    initial_state: Sequence[int] | array,
    step_fn: Callable[[array], array],
    steps: int,
    *,
    discovery_step_budget: int = 20_000,
) -> PredictiveExecutionResult:
    """Exact cycle-jumping for deterministic finite-state maps via Brent (1980).

    Mathematical basis:
        For any deterministic map F: S -> S on a finite state space S, the orbit
        x_t = F^t(x_0) is eventually periodic with minimal transient mu >= 0 and
        minimal period lambda >= 1. For all T >= mu,
            F^T(x_0) = F^{mu + ((T - mu) mod lambda)}(x_0).

    Anti-false-positive guarantee:
        Candidate cycle matches are verified by exact byte-for-byte state
        equality (not hash equality alone). If no cycle is detected within
        `discovery_step_budget`, execution continues conventionally to `steps`.
    """
    t_total0 = time.perf_counter_ns()
    if steps < 0:
        raise ValueError("steps must be non-negative")

    def _safe_step(buf: array) -> array:
        # Always snapshot the step output so mutable shared-buffer step_fn
        # implementations cannot alias tortoise/hare across invocations.
        nxt = step_fn(buf)
        if isinstance(nxt, array) and nxt.typecode == "q":
            return nxt[:]
        return array("q", nxt)

    cur = array("q", initial_state)
    if steps == 0:
        now = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=cur,
            steps_requested=0,
            steps_executed_conventionally=0,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis="Identity (0 steps)",
                soundness_class="CONVENTIONAL_FALLBACK",
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=0,
            total_ns=now - t_total0,
            fallback_reason="ZERO_STEPS",
        )

    t_disc0 = time.perf_counter_ns()
    power = 1
    lam = 1
    tortoise = array("q", cur)
    tortoise_bytes = _canonical_i64_state_bytes(tortoise)
    hare = _safe_step(cur)
    hare_bytes = _canonical_i64_state_bytes(hare)
    steps_taken = 1
    phase1_steps = 1
    budget = min(steps, discovery_step_budget)

    found_cycle = False
    while steps_taken < budget:
        if tortoise_bytes == hare_bytes:
            found_cycle = True
            break
        if power == lam:
            tortoise = array("q", hare)
            tortoise_bytes = hare_bytes
            power *= 2
            lam = 0
        hare = _safe_step(hare)
        hare_bytes = _canonical_i64_state_bytes(hare)
        steps_taken += 1
        phase1_steps += 1
        lam += 1

    if not found_cycle and tortoise_bytes == hare_bytes:
        found_cycle = True

    if not found_cycle:
        # Fallback: finish remaining steps conventionally
        t_exec0 = time.perf_counter_ns()
        disc_ns = t_exec0 - t_disc0
        while steps_taken < steps:
            hare = _safe_step(hare)
            steps_taken += 1
        t_end = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=hare,
            steps_requested=steps,
            steps_executed_conventionally=steps_taken,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis="Brent (1980) cycle search exhausted budget",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={
                    "discovery_step_budget": discovery_step_budget,
                    "phase1_steps": phase1_steps,
                },
            ),
            discovery_ns=disc_ns,
            verification_ns=0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t_total0,
            fallback_reason="NO_CYCLE_WITHIN_BUDGET",
        )

    # Phase 2: Find exact transient mu
    t_ver0 = time.perf_counter_ns()
    tortoise = array("q", initial_state)
    hare = array("q", initial_state)
    phase2_steps = 0
    for _ in range(lam):
        hare = _safe_step(hare)
        steps_taken += 1
        phase2_steps += 1
    mu = 0
    while _canonical_i64_state_bytes(tortoise) != _canonical_i64_state_bytes(hare):
        tortoise = _safe_step(tortoise)
        hare = _safe_step(hare)
        steps_taken += 2
        phase2_steps += 2
        mu += 1

    # Independent verification: advance tortoise by lam and confirm exact byte equality
    check = array("q", tortoise)
    verify_steps = 0
    for _ in range(lam):
        check = _safe_step(check)
        steps_taken += 1
        verify_steps += 1
    if _canonical_i64_state_bytes(check) != _canonical_i64_state_bytes(tortoise):
        raise AssertionError("Cycle verification failed exact byte-equality check")

    t_exec0 = time.perf_counter_ns()
    disc_ns = t_ver0 - t_disc0
    ver_ns = t_exec0 - t_ver0

    tail_steps = 0
    if steps <= mu:
        rem_state = array("q", initial_state)
        for _ in range(steps):
            rem_state = _safe_step(rem_state)
            steps_taken += 1
            tail_steps += 1
    else:
        rem = (steps - mu) % lam
        rem_state = array("q", tortoise)
        for _ in range(rem):
            rem_state = _safe_step(rem_state)
            steps_taken += 1
            tail_steps += 1

    t_end = time.perf_counter_ns()
    return PredictiveExecutionResult(
        final_state=rem_state,
        steps_requested=steps,
        steps_executed_conventionally=steps_taken,
        accelerated=steps > steps_taken,
        certificate=PredictiveCertificate(
            method_used="cycle_jump_brent",
            known_literature_basis="Brent (1980) cycle detection + exact byte-equality witness",
            soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
            details={
                "mu": mu,
                "lambda": lam,
                "phase1_steps": phase1_steps,
                "phase2_steps": phase2_steps,
                "verify_steps": verify_steps,
                "tail_steps": tail_steps,
                "step_regression": steps_taken > steps,
                "logical_step_speedup": steps / max(steps_taken, 1),
                "assumptions": ["step_fn is pure, deterministic, and depends solely on canonical state bytes"],
                "state_sha256": hashlib.sha256(_canonical_i64_state_bytes(rem_state)).hexdigest()[:16],
            },
        ),
        discovery_ns=disc_ns,
        verification_ns=ver_ns,
        execution_ns=t_end - t_exec0,
        total_ns=t_end - t_total0,
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# 2. Hashlife Quadtree (Gosper 1984) for Conway (B3/S23) & HighLife (B36/S23)
# ---------------------------------------------------------------------------

class _HLNode:
    __slots__ = ("level", "nw", "ne", "sw", "se", "population", "_hash", "result_cache")

    def __init__(
        self,
        level: int,
        nw: "_HLNode | int",
        ne: "_HLNode | int",
        sw: "_HLNode | int",
        se: "_HLNode | int",
        population: int,
    ) -> None:
        self.level = level
        self.nw = nw
        self.ne = ne
        self.sw = sw
        self.se = se
        self.population = population
        self._hash = hash((level, id(nw) if level > 1 else nw, id(ne) if level > 1 else ne, id(sw) if level > 1 else sw, id(se) if level > 1 else se))
        self.result_cache: dict[int, "_HLNode"] = {}

    def __hash__(self) -> int:
        return self._hash


class HashlifeCacheLimitExceeded(RuntimeError):
    """Raised when Hashlife node interning exceeds the configured budget."""


class HashlifeEngine:
    """Canonical Hashlife quadtree engine for outer-totalistic 2D binary CAs.

    Supports Conway's Life (B3/S23) and HighLife (B36/S23) over an unbounded
    zero-padded plane, plus a strict light-cone interiority check when used
    as an exact accelerator for finite-boundary S3 grids.
    """

    def __init__(self, rule: str = "conway", *, max_nodes: int | None = 500_000) -> None:
        if rule not in {"conway", "highlife"}:
            raise ValueError(f"Unsupported Hashlife rule: {rule!r}")
        if max_nodes is not None and max_nodes <= 0:
            raise ValueError("max_nodes must be positive or None")
        self.rule = rule
        self.max_nodes = max_nodes
        self._birth = {3} if rule == "conway" else {3, 6}
        self._survive = {2, 3}
        self._intern: dict[tuple[int, Any, Any, Any, Any], _HLNode] = {}
        self._empty: dict[int, _HLNode] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.result_cache_entries = 0

    def join(self, nw: Any, ne: Any, sw: Any, se: Any) -> _HLNode:
        if isinstance(nw, int):
            level = 1
            key = (1, nw, ne, sw, se)
            pop = nw + ne + sw + se
        else:
            level = nw.level + 1
            key = (level, id(nw), id(ne), id(sw), id(se))
            pop = nw.population + ne.population + sw.population + se.population
        node = self._intern.get(key)
        if node is None:
            if self.max_nodes is not None and len(self._intern) >= self.max_nodes:
                raise HashlifeCacheLimitExceeded(
                    f"Hashlife intern table reached max_nodes={self.max_nodes}"
                )
            node = _HLNode(level, nw, ne, sw, se, pop)
            self._intern[key] = node
        return node

    def clear_caches(self) -> None:
        """Release all interned quadtree nodes and memoized step results."""
        self._intern.clear()
        self._empty.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.result_cache_entries = 0

    def telemetry(self) -> dict[str, int]:
        """Return deterministic memory and cache utilization telemetry."""
        interned_nodes = len(self._intern)
        sample_node_bytes = (
            sys.getsizeof(next(iter(self._intern.values()))) if self._intern else 112
        )
        estimated_memory_bytes = (
            sys.getsizeof(self._intern)
            + sys.getsizeof(self._empty)
            + interned_nodes * (sample_node_bytes + 64)
            + self.result_cache_entries * 48
        )
        return {
            "interned_nodes": interned_nodes,
            "result_cache_entries": self.result_cache_entries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "estimated_memory_bytes": estimated_memory_bytes,
        }

    def empty(self, level: int) -> _HLNode:
        if level in self._empty:
            return self._empty[level]
        if level == 1:
            n = self.join(0, 0, 0, 0)
        else:
            sub = self.empty(level - 1)
            n = self.join(sub, sub, sub, sub)
        self._empty[level] = n
        return n

    def _life_cell(self, center: int, neighbors_sum: int) -> int:
        if center == 1:
            return 1 if neighbors_sum in self._survive else 0
        return 1 if neighbors_sum in self._birth else 0

    def _base_step(self, node: _HLNode) -> _HLNode:
        """Advance a level-2 (4x4) node by 1 step to produce its central level-1 (2x2) node."""
        assert node.level == 2
        nw, ne, sw, se = node.nw, node.ne, node.sw, node.se
        # 4x4 grid values
        g00, g01, g02, g03 = nw.nw, nw.ne, ne.nw, ne.ne
        g10, g11, g12, g13 = nw.sw, nw.se, ne.sw, ne.se
        g20, g21, g22, g23 = sw.nw, sw.ne, se.nw, se.ne
        g30, g31, g32, g33 = sw.sw, sw.se, se.sw, se.se

        c11 = self._life_cell(g11, g00 + g01 + g02 + g10 + g12 + g20 + g21 + g22)
        c12 = self._life_cell(g12, g01 + g02 + g03 + g11 + g13 + g21 + g22 + g23)
        c21 = self._life_cell(g21, g10 + g11 + g12 + g20 + g22 + g30 + g31 + g32)
        c22 = self._life_cell(g22, g11 + g12 + g13 + g21 + g23 + g31 + g32 + g33)
        return self.join(c11, c12, c21, c22)

    def _centered_sub(self, node: _HLNode) -> _HLNode:
        return self.join(node.nw.se, node.ne.sw, node.sw.ne, node.se.nw)

    def _centered_horiz(self, left: _HLNode, right: _HLNode) -> _HLNode:
        return self.join(left.ne.se, right.nw.sw, left.se.ne, right.sw.nw)

    def _centered_vert(self, top: _HLNode, bottom: _HLNode) -> _HLNode:
        return self.join(top.sw.se, top.se.sw, bottom.nw.ne, bottom.ne.nw)

    def _centered_sub_sub(self, node: _HLNode) -> _HLNode:
        return self.join(node.nw.se.se, node.ne.sw.sw, node.sw.ne.ne, node.se.nw.nw)

    def evolve(self, node: _HLNode, step_log2: int) -> _HLNode:
        """Return central (level - 1) node advanced by 2**step_log2 steps (0 <= step_log2 <= level - 2)."""
        assert 0 <= step_log2 <= node.level - 2
        if node.population == 0:
            return self.empty(node.level - 1)
        cached = node.result_cache.get(step_log2)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        if node.level == 2:
            res = self._base_step(node)
            node.result_cache[step_log2] = res
            self.result_cache_entries += 1
            return res

        # Build 9 overlapping (level - 1) subnodes
        n00 = node.nw
        n01 = self.join(node.nw.ne, node.ne.nw, node.nw.se, node.ne.sw)
        n02 = node.ne
        n10 = self.join(node.nw.sw, node.nw.se, node.sw.nw, node.sw.ne)
        n11 = self._centered_sub(node)
        n12 = self.join(node.ne.sw, node.ne.se, node.se.nw, node.se.ne)
        n20 = node.sw
        n21 = self.join(node.sw.ne, node.se.nw, node.sw.se, node.se.sw)
        n22 = node.se

        if step_log2 == node.level - 2:
            # Full Gosper macrostep: two half-steps of 2**(level - 3)
            half_log2 = node.level - 3
            s00 = self.evolve(n00, half_log2)
            s01 = self.evolve(n01, half_log2)
            s02 = self.evolve(n02, half_log2)
            s10 = self.evolve(n10, half_log2)
            s11 = self.evolve(n11, half_log2)
            s12 = self.evolve(n12, half_log2)
            s20 = self.evolve(n20, half_log2)
            s21 = self.evolve(n21, half_log2)
            s22 = self.evolve(n22, half_log2)
            res = self.join(
                self.evolve(self.join(s00, s01, s10, s11), half_log2),
                self.evolve(self.join(s01, s02, s11, s12), half_log2),
                self.evolve(self.join(s10, s11, s20, s21), half_log2),
                self.evolve(self.join(s11, s12, s21, s22), half_log2),
            )
        else:
            # Advance 9 subnodes by 2**step_log2 directly, then take centered sub-subnodes (no second step)
            s00 = self.evolve(n00, step_log2)
            s01 = self.evolve(n01, step_log2)
            s02 = self.evolve(n02, step_log2)
            s10 = self.evolve(n10, step_log2)
            s11 = self.evolve(n11, step_log2)
            s12 = self.evolve(n12, step_log2)
            s20 = self.evolve(n20, step_log2)
            s21 = self.evolve(n21, step_log2)
            s22 = self.evolve(n22, step_log2)
            res = self.join(
                self._centered_sub(self.join(s00, s01, s10, s11)),
                self._centered_sub(self.join(s01, s02, s11, s12)),
                self._centered_sub(self.join(s10, s11, s20, s21)),
                self._centered_sub(self.join(s11, s12, s21, s22)),
            )
        node.result_cache[step_log2] = res
        self.result_cache_entries += 1
        return res

    def _build_from_coords(self, live_coords: set[tuple[int, int]], r0: int, c0: int, level: int) -> _HLNode:
        size = 1 << level
        if level == 1:
            return self.join(
                1 if (r0, c0) in live_coords else 0,
                1 if (r0, c0 + 1) in live_coords else 0,
                1 if (r0 + 1, c0) in live_coords else 0,
                1 if (r0 + 1, c0 + 1) in live_coords else 0,
            )
        # Fast empty prune
        has_any = any(r0 <= r < r0 + size and c0 <= c < c0 + size for r, c in live_coords)
        if not has_any:
            return self.empty(level)
        half = size >> 1
        return self.join(
            self._build_from_coords(live_coords, r0, c0, level - 1),
            self._build_from_coords(live_coords, r0, c0 + half, level - 1),
            self._build_from_coords(live_coords, r0 + half, c0, level - 1),
            self._build_from_coords(live_coords, r0 + half, c0 + half, level - 1),
        )

    def _extract_coords(self, node: _HLNode, r0: int, c0: int, out: set[tuple[int, int]]) -> None:
        if node.population == 0:
            return
        if node.level == 1:
            if node.nw:
                out.add((r0, c0))
            if node.ne:
                out.add((r0, c0 + 1))
            if node.sw:
                out.add((r0 + 1, c0))
            if node.se:
                out.add((r0 + 1, c0 + 1))
            return
        half = 1 << (node.level - 1)
        self._extract_coords(node.nw, r0, c0, out)
        self._extract_coords(node.ne, r0, c0 + half, out)
        self._extract_coords(node.sw, r0 + half, c0, out)
        self._extract_coords(node.se, r0 + half, c0 + half, out)

    def advance_unbounded(self, live_coords: set[tuple[int, int]], steps: int) -> set[tuple[int, int]]:
        """Advance an unbounded zero-padded pattern by exact `steps` generations."""
        if steps < 0:
            raise ValueError("steps must be non-negative")
        if steps == 0 or not live_coords:
            return set(live_coords) if steps == 0 else set()

        min_r = min(r for r, _ in live_coords)
        max_r = max(r for r, _ in live_coords)
        min_c = min(c for _, c in live_coords)
        max_c = max(c for _, c in live_coords)
        span = max(max_r - min_r + 1, max_c - min_c + 1) + 2 * steps + 4
        level = 2
        while (1 << (level - 1)) < span:
            level += 1
        origin_r = min_r - steps - 2
        origin_c = min_c - steps - 2
        # Shift origin so center of root covers [origin_r, origin_r + 2^level)
        pad = ((1 << level) - (max_r - min_r + 1)) // 2
        origin_r = min_r - max(pad, steps + 2)
        pad_c = ((1 << level) - (max_c - min_c + 1)) // 2
        origin_c = min_c - max(pad_c, steps + 2)

        root = self._build_from_coords(live_coords, origin_r, origin_c, level)
        cur_r, cur_c = origin_r, origin_c

        remaining = steps
        while remaining > 0:
            # Ensure root has sufficient border padding for the next power-of-2 step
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
            # Also wrap in one empty ring so centered result doesn't clip active cells
            e = self.empty(root.level - 1)
            root = self.join(
                self.join(e, e, e, root.nw),
                self.join(e, e, root.ne, e),
                self.join(e, root.sw, e, e),
                self.join(root.se, e, e, e),
            )
            cur_r -= 1 << (root.level - 2)
            cur_c -= 1 << (root.level - 2)

            root = self.evolve(root, bit)
            cur_r += 1 << (root.level - 1)
            cur_c += 1 << (root.level - 1)
            remaining -= 1 << bit

        out: set[tuple[int, int]] = set()
        self._extract_coords(root, cur_r, cur_c, out)
        return out


def check_finite_boundary_lightcone_safety(
    state: Sequence[int] | array,
    width: int,
    height: int,
    steps: int,
) -> tuple[bool, dict[str, int]]:
    """Verify whether live cells stay strictly inside [0, width) x [0, height) over `steps`.

    Because speed-of-light in radius-1 Moore CAs is 1 cell/step, if every initial
    live cell (r, c) satisfies:
        r - steps >= 0, r + steps < height, c - steps >= 0, c + steps < width,
    no live cell can ever reach or interact with the finite boundary during [0, steps],
    making unbounded Hashlife mathematically identical to finite-boundary S3 execution.
    """
    live = [(idx // width, idx % width) for idx, v in enumerate(state) if v != 0]
    if not live:
        return True, {"live_count": 0}
    min_r = min(r for r, _ in live)
    max_r = max(r for r, _ in live)
    min_c = min(c for _, c in live)
    max_c = max(c for _, c in live)
    safe = (
        min_r - steps >= 0
        and max_r + steps < height
        and min_c - steps >= 0
        and max_c + steps < width
    )
    return safe, {
        "live_count": len(live),
        "min_r": min_r,
        "max_r": max_r,
        "min_c": min_c,
        "max_c": max_c,
    }


def run_hashlife_finite_grid(
    initial_state: Sequence[int] | array,
    width: int,
    height: int,
    steps: int,
    *,
    rule: str = "conway",
    fallback_step_fn: Callable[[array], array] | None = None,
    max_nodes: int | None = 500_000,
) -> PredictiveExecutionResult:
    """Run Hashlife on a finite WxH grid if and only if light-cone safety holds."""
    t_total0 = time.perf_counter_ns()
    safe, bbox = check_finite_boundary_lightcone_safety(initial_state, width, height, steps)
    t_ver1 = time.perf_counter_ns()
    if not safe:
        if fallback_step_fn is None:
            raise ValueError("Hashlife finite-boundary light-cone unsafe and no fallback_step_fn supplied")
        t_exec0 = time.perf_counter_ns()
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
                known_literature_basis="Light-cone boundary check rejected unbounded Hashlife",
                soundness_class="CONVENTIONAL_FALLBACK",
                details=bbox,
            ),
            discovery_ns=0,
            verification_ns=t_ver1 - t_total0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t_total0,
            fallback_reason="BOUNDARY_LIGHTCONE_UNSAFE",
        )

    t_exec0 = time.perf_counter_ns()
    engine = HashlifeEngine(rule=rule, max_nodes=max_nodes)
    live_coords = {(idx // width, idx % width) for idx, v in enumerate(initial_state) if v != 0}
    try:
        out_coords = engine.advance_unbounded(live_coords, steps)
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
                known_literature_basis="Hashlife node cache limit exceeded; executed conventional fallback",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={**bbox, **engine.telemetry(), "max_nodes": max_nodes},
            ),
            discovery_ns=0,
            verification_ns=t_ver1 - t_total0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t_total0,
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
            method_used="hashlife_quadtree",
            known_literature_basis="Gosper (1984) Hashlife + speed-of-light interiority certificate",
            soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
            details={
                "rule": rule,
                "assumptions": ["Grid satisfies zero-boundary light-cone isolation over target horizon and outer-totalistic rule"],
                **engine.telemetry(),
                **bbox,
            },
        ),
        discovery_ns=0,
        verification_ns=t_ver1 - t_total0,
        execution_ns=t_end - t_exec0,
        total_ns=t_end - t_total0,
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# 3. Exact Integer Linear/Affine Recurrence Matrix Exponentiation
# ---------------------------------------------------------------------------

def _mat_mul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    k_len = len(b)
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(k_len):
            aik = ai[k]
            if aik == 0:
                continue
            bk = b[k]
            for j in range(m):
                oi[j] += aik * bk[j]
    return out


def _mat_pow_int(mat: list[list[int]], exp: int) -> list[list[int]]:
    n = len(mat)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in mat]
    e = exp
    while e > 0:
        if e & 1:
            res = _mat_mul_int(res, base)
        base = _mat_mul_int(base, base)
        e >>= 1
    return res


def run_certified_linear_recurrence(
    coeffs: Sequence[int],
    initial_terms: Sequence[int],
    target_index: int,
    *,
    constant_term: int = 0,
) -> PredictiveExecutionResult:
    """Exact O(d^3 log T) evaluation of a certified integer affine recurrence:

        s[n] = sum_{j=0}^{d-1} coeffs[j] * s[n - 1 - j] + constant_term
    """
    t0 = time.perf_counter_ns()
    d = len(coeffs)
    if len(initial_terms) != d or d == 0:
        raise ValueError("initial_terms length must match non-empty coeffs")
    if target_index < 0:
        raise ValueError("target_index must be non-negative")
    if target_index < d:
        t1 = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=int(initial_terms[target_index]),
            steps_requested=target_index,
            steps_executed_conventionally=0,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="linear_recurrence_matmul",
                known_literature_basis="Direct lookup for index < recurrence order d",
                soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
                details={"order": d, "assumptions": ["Caller-supplied recurrence order and unbounded exact integer semantics"]},
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=t1 - t0,
            total_ns=t1 - t0,
        )

    dim = d + 1
    mat = [[0] * dim for _ in range(dim)]
    for j in range(d):
        mat[0][j] = int(coeffs[j])
    mat[0][d] = int(constant_term)
    for i in range(1, d):
        mat[i][i - 1] = 1
    mat[d][d] = 1

    vec = [int(initial_terms[d - 1 - j]) for j in range(d)] + [1]
    mp = _mat_pow_int(mat, target_index - d + 1)
    ans = sum(mp[0][j] * vec[j] for j in range(dim))
    t1 = time.perf_counter_ns()
    return PredictiveExecutionResult(
        final_state=ans,
        steps_requested=target_index,
        steps_executed_conventionally=0,
        accelerated=True,
        certificate=PredictiveCertificate(
            method_used="linear_recurrence_matmul",
            known_literature_basis="Binary exponentiation of companion matrix over Z (O(d^3 log T))",
            soundness_class="MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
            details={
                "order": d,
                "constant_term": constant_term,
                "assumptions": ["Caller-supplied exact linear recurrence coefficients over unbounded integers Z"],
            },
        ),
        discovery_ns=0,
        verification_ns=0,
        execution_ns=t1 - t0,
        total_ns=t1 - t0,
    )


def _solve_rational_linear_system(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction] | None:
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv_val
        for r in range(n):
            if r == col or aug[r][col] == 0:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def discover_and_verify_integer_recurrence(
    prefix_terms: Sequence[int],
    *,
    max_order: int = 8,
    min_verify_tail: int = 4,
) -> tuple[list[int] | None, str | None]:
    """Attempt exact Hankel linear recurrence discovery with held-out tail verification.

    Returns (coeffs, None) only if integer coefficients exactly reproduce every
    remaining term in the held-out verification tail. Otherwise returns
    (None, rejection_reason).
    """
    m = len(prefix_terms)
    if m == 0:
        return None, "NO_VERIFIED_INTEGER_RECURRENCE"
    # Degenerate all-zero sequence: Hankel determinants are identically zero,
    # yet s[n] = 0 * s[n - 1] is exact once at least 1 + min_verify_tail terms agree.
    if all(x == 0 for x in prefix_terms):
        if m >= 1 + min_verify_tail:
            return [0], None
        return None, "NO_VERIFIED_INTEGER_RECURRENCE"

    for d in range(1, max_order + 1):
        if 2 * d + min_verify_tail > m:
            break
        mat = [
            [Fraction(prefix_terms[d + i - 1 - j]) for j in range(d)]
            for i in range(d)
        ]
        rhs = [Fraction(prefix_terms[d + i]) for i in range(d)]
        sol = _solve_rational_linear_system(mat, rhs)
        if sol is None or any(x.denominator != 1 for x in sol):
            continue
        coeffs = [int(x.numerator) for x in sol]
        # Verify on full remaining tail [2d, m)
        ok = True
        for k in range(2 * d, m):
            pred = sum(coeffs[j] * prefix_terms[k - 1 - j] for j in range(d))
            if pred != prefix_terms[k]:
                ok = False
                break
        if ok:
            return coeffs, None
    return None, "NO_VERIFIED_INTEGER_RECURRENCE"


def discover_recurrence_with_transient(
    prefix_terms: Sequence[int],
    *,
    max_order: int = 8,
    min_verify_tail: int = 4,
    max_transient: int = 8,
) -> tuple[int, list[int] | None, str | None]:
    """Minimal-order transient-aware Hankel search returning (transient_offset, coeffs, reason)."""
    m = len(prefix_terms)
    max_off = min(max_transient, max(0, m - (1 + min_verify_tail)))
    for d in range(1, max_order + 1):
        for offset in range(0, max_off + 1):
            coeffs, _ = discover_and_verify_integer_recurrence(
                prefix_terms[offset:], max_order=d, min_verify_tail=min_verify_tail
            )
            if coeffs is not None:
                return offset, coeffs, None
    return 0, None, "NO_VERIFIED_INTEGER_RECURRENCE"


def run_empirical_sequence_prediction(
    step_generator: Callable[[], Sequence[int]],
    prefix_len: int,
    target_index: int,
    *,
    max_order: int = 8,
    min_verify_tail: int = 4,
    conventional_eval: Callable[[int], int] | None = None,
) -> PredictiveExecutionResult:
    """Discover a linear recurrence from a prefix, verify on held-out tail, or fallback."""
    t0 = time.perf_counter_ns()
    prefix = list(step_generator())
    if len(prefix) < prefix_len:
        raise ValueError("prefix shorter than prefix_len")
    prefix = prefix[:prefix_len]
    t_disc0 = time.perf_counter_ns()
    coeffs, reason = discover_and_verify_integer_recurrence(
        prefix, max_order=max_order, min_verify_tail=min_verify_tail
    )
    t_disc1 = time.perf_counter_ns()
    if coeffs is None:
        t_exec0 = time.perf_counter_ns()
        if conventional_eval is None:
            raise ValueError("No verified recurrence and no conventional_eval fallback")
        val = conventional_eval(target_index)
        t_end = time.perf_counter_ns()
        return PredictiveExecutionResult(
            final_state=val,
            steps_requested=target_index,
            steps_executed_conventionally=target_index,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="conventional_fallback",
                known_literature_basis="Hankel linear recurrence discovery rejected on verification tail",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={"prefix_len": prefix_len, "max_order": max_order},
            ),
            discovery_ns=t_disc1 - t_disc0,
            verification_ns=0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t0,
            fallback_reason=reason,
        )

    res = run_certified_linear_recurrence(coeffs, prefix[: len(coeffs)], target_index)
    t_end = time.perf_counter_ns()
    return PredictiveExecutionResult(
        final_state=res.final_state,
        steps_requested=target_index,
        steps_executed_conventionally=prefix_len,
        accelerated=target_index > prefix_len,
        certificate=PredictiveCertificate(
            method_used="linear_recurrence_matmul",
            known_literature_basis="Hankel discovery + companion matrix binary exponentiation",
            soundness_class="EMPIRICALLY_SUPPORTED",
            details={
                "order": len(coeffs),
                "coeffs": coeffs,
                "prefix_len": prefix_len,
                "verify_tail": prefix_len - 2 * len(coeffs),
                "v2_correctness_class": "EMPIRICALLY_SUPPORTED",
            },
        ),
        discovery_ns=t_disc1 - t_disc0,
        verification_ns=0,
        execution_ns=res.execution_ns,
        total_ns=t_end - t0,
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# 4. Opt-in Integration with S3ComputeToolkit
# ---------------------------------------------------------------------------

class PredictiveComputeToolkit:
    """Experimental opt-in wrapper over S3ComputeToolkit adding exact prediction.

    Does not modify S3ComputeToolkit or S3ComputeRuntime defaults.
    """

    def __init__(self, toolkit: Any) -> None:
        self.toolkit = toolkit

    def run_steps(
        self,
        name: str,
        initial_state: Sequence[int] | array,
        width: int,
        height: int,
        steps: int,
        *,
        strategy: str = "auto",
        discovery_step_budget: int = 20_000,
    ) -> PredictiveExecutionResult:
        """Execute `steps` of a registered S3 CA kernel using exact acceleration when safe."""
        if strategy not in {"auto", "brent", "hashlife", "conventional"}:
            raise ValueError(f"Unsupported strategy: {strategy!r}")

        if name in self.toolkit.prepared:
            existing = self.toolkit.prepare(name, width, height, initial_state) if False else None
            # Only release if dimensions changed; reuse compiled .so otherwise.
            try:
                prepared = self.toolkit.prepare(name, width, height, initial_state)
            except ValueError:
                self.toolkit.release(name)
                prepared = self.toolkit.prepare(name, width, height, initial_state)
        else:
            prepared = self.toolkit.prepare(name, width, height, initial_state)

        def _single_step(buf: array) -> array:
            prepared.reset(buf)
            prepared.step()
            return prepared.snapshot()

        if strategy == "conventional":
            t0 = time.perf_counter_ns()
            cur = array("q", initial_state)
            for _ in range(steps):
                cur = _single_step(cur)
            t1 = time.perf_counter_ns()
            return PredictiveExecutionResult(
                final_state=cur,
                steps_requested=steps,
                steps_executed_conventionally=steps,
                accelerated=False,
                certificate=PredictiveCertificate(
                    method_used="conventional_fallback",
                    known_literature_basis="Direct S3 Compute step-by-step execution",
                    soundness_class="CONVENTIONAL_FALLBACK",
                ),
                discovery_ns=0,
                verification_ns=0,
                execution_ns=t1 - t0,
                total_ns=t1 - t0,
                fallback_reason="EXPLICIT_CONVENTIONAL_STRATEGY",
            )

        if strategy == "hashlife" or (strategy == "auto" and name in {"conway", "highlife"}):
            safe, _ = check_finite_boundary_lightcone_safety(initial_state, width, height, steps)
            if safe:
                return run_hashlife_finite_grid(
                    initial_state, width, height, steps, rule=name, fallback_step_fn=_single_step
                )
            if strategy == "hashlife":
                return run_hashlife_finite_grid(
                    initial_state, width, height, steps, rule=name, fallback_step_fn=_single_step
                )

        if strategy in {"auto", "brent"}:
            return run_cycle_jump_brent(
                initial_state,
                _single_step,
                steps,
                discovery_step_budget=discovery_step_budget,
            )

        return self.run_steps(name, initial_state, width, height, steps, strategy="conventional")
