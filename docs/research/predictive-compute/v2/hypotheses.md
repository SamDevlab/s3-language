# Scientific Hypotheses — S3 Predictive Compute V2

- **H1 (Sound IR Structure Recognition & Zero False Positives):**
  Static analysis over real S3 IR coupled with the Proof Obligation Engine correctly accepts and certifies scalar affine, coupled linear, and coupled affine integer/modular loops with $100\%$ bit-exactness on valid benchmarks while rejecting $100\%$ of adversarial traps (`f64`, signed `i64` overflow, side-effect writes, memory aliasing, early exits, non-affine updates) with zero silent miscompilations.
- **H2 (Sublinear Asymptotic Acceleration up to $T = 10^{12}$):**
  Over large horizons ($T \ge 10^6$ up to $T = 10^{12}$), certified IR closed-form / matrix exponentiation and fast-doubling Fibonacci achieve $>1000\times$ end-to-end speedup over conventional execution (which is computationally infeasible at $T=10^{12}$) while paying $<10\text{ ms}$ discovery+verification cost.
- **H3 (Exact GF(2) Fast-Forward for Linear Cellular Automata):**
  For finite Rule 90 and Rule 150 ($W = 64..256$) under both periodic and fixed-zero boundaries, bit-packed $A^T x_0$ exponentiation produces $100\%$ exact agreement with exhaustive/direct stepping while beating conventional simulation for sufficiently large $T$ ($T \ge 10^4..10^{12}$), and strictly rejects nonlinear Rule 30 via mathematical linearity checks.
- **H4 (Finite-Boundary Hashlife V2 — Scoped Performance vs Overhead):**
  Domain-keyed wall-masked Hashlife V2 eliminates boundary-clipping errors completely ($100\%$ exact parity across corners, edges, gliders hitting walls, and random grids) and achieves clear speedup on repetitive/long-horizon or warm-cache finite Conway grids, while small-grid or dense cold chaotic grids expose honest `NO_GO` speedups relative to native C11 bitboards.
- **H5 (Native C11 vs Python Runtime Bottleneck):**
  Moving finite-state cycle jumping and 1D/2D CA stepping into C11 reduces per-step overhead by $>10\times$ compared to the Python predictive loop while preserving bit-exact results.
- **H6 (Cost-Model Strategy Selector Avoids Net Slowdown):**
  Using explicit discovery/verification vs step-cost estimation ensures net speedup $\ge 0.9\times$ (i.e. prevents costly predictive overhead) on tiny horizons ($T \le 25$) and high-chaos fallbacks by selecting conventional execution directly.

