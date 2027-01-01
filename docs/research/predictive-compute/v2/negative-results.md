# Negative Results & Theoretical Boundaries — S3 Predictive Compute V2

Pre-registered criteria for recording `NO_GO`, rejection, or negative results without concealing limitations:

1. **Rice's Theorem / General Undecidability Boundary:**
   Equivalence of arbitrary loops with general branching, heap pointer aliasing, or undecidable termination cannot be decided in general. The S3 Recognizer is intentionally **incomplete** outside decidable affine/linear IR fragments and returns conservative `UNVERIFIED` / `REJECTED` fallbacks cleanly.
2. **Non-Linear Chaotic Cellular Automata (Rule 30):**
   Rule 30 is non-linear over $\mathbb{F}_2$ and exhibits exponential transient/cycle lengths on typical widths ($W \ge 32$). Both GF(2) linearity verification and budget-capped Brent cycle jumping must reject / fall back to conventional evaluation with bounded discovery loss.
3. **IEEE-754 Floating-Point Non-Associativity (`f64`):**
   Rewriting `(sum + x_i)` or floating-point affine updates via closed forms or matrix powers alters rounding order and can violate bit-exact `f64` semantics; therefore `f64` loops are **strictly rejected**.
4. **Signed `i64` Overflow Semantics:**
   On S3 `i64` checked semantics (without explicit modular wrapping), closed-form substitution for $x_{t+1} = a x_t + b$ is unsafe whenever any reachable value leaves $[-2^{63}, 2^{63}-1]$. The verifier rejects out-of-range trajectories unless the loop explicitly operates modulo $m$ (`MODULAR`) or wrapping (`I64_WRAPPING`).
5. **Cold-Cache & Small-Horizon Break-Even Failure:**
   Matrix squaring, IR parsing, and quadtree allocation have fixed setup cost ($10$–$1000\,\mu\text{s}$). For $T \le 50$, conventional compiled C11 / S3 execution outperforms predictive setup; forcing predictive mode without cost gating yields $< 1\times$ speedup (`NEGATIVE_BREAK_EVEN`).
6. **Hashlife Memory Growth & Dense Chaos:**
   Random dense finite Conway grids generate exponentially many distinct quadtree tiles, filling cache capacity (`max_nodes`) and causing Hashlife V2 cold single-query latency to lose against C11 bitboard simulation — this boundary must be measured and reported transparently.

