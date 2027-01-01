# Algorithm Comparison Matrix — S3 Predictive Compute V2

| Method | Applicable Domain | Discovery Time | Verification Time | Execution Time | Peak Extra Space | Exactness Guarantee | Failure / Fallback Mode |
|---|---|---|---|---|---|---|---|
| **Conventional Loop (S3 / C11)** | Any deterministic `step_fn` / IR | $0$ | $0$ | $O(T \cdot |S|)$ | $O(|S|)$ | Reference definition | Always available baseline |
| **Brent Cycle Jump** | Deterministic finite state $S$ | $O(\mu + \lambda)$ steps (capped by budget) | $O(\lambda)$ byte check | $O(\text{rem})$ | $O(|S|)$ | `PROVED_EXACT` via witness | Exhausts budget on long-period/chaotic orbits (Rule 30) |
| **IR Scalar Affine Closed-Form** | $x_{t+1} = a x_t + b$ on $\mathbb{Z}, \mathbb{Z}/m\mathbb{Z}$, safe `i64` | $O(|V| + |E|)$ IR scan | $O(|B|)$ symbolic + interval check | $O(\log T)$ ops | $O(1)$ | `FORMALLY_PROVED` or `WITH_ASSUMPTIONS` | Side effects, alias, `i64` overflow, `f64`, early exit |
| **IR Linear/Affine Matrix Pow** | Coupled $d$-var system $x_{t+1} = A x_t + b$ | $O(|V| + |E|)$ IR scan | Symbolic step parity + interval | $O(d^3 \log T)$ ops | $O(d^2)$ | `FORMALLY_PROVED` or `WITH_ASSUMPTIONS` | $d > d_{\max}$, non-affine op, overflow |
| **Fast Doubling Fibonacci** | $F_{n+1} = F_n + F_{n-1}$ | $O(1)$ specialized match | Base + identity check | $O(\log T)$ (3 muls/bit) | $O(\log F_T)$ | `FORMALLY_PROVED` | Generalizes only to $(1,1)$ Fibonacci family |
| **GF(2) Bitmatrix Pow** | Rule 90 & Rule 150 (periodic / zero-wall) | $O(W)$ linear probe | $W+1$ linearity check ($F(u\oplus v)=F(u)\oplus F(v)$) | $O(W^2 \log T)$ bit-ops | $O(W^2)$ bits | `PROVED_EXACT` (basis completeness) | Nonlinear Rule 30 / Rule 110 rejected cleanly |
| **Hashlife V1 (Light-Cone)** | 2D Conway/HighLife interior patterns | $O(|S|)$ bbox check | $O(|S|)$ light-cone safety | $O(\log T)$ (repetitive) | Bounded node table | `PROVED_EXACT` | Rejected as soon as light cone touches border |
| **Hashlife V2 (Wall-Masked)** | Finite $W \times H$ Conway/HighLife | $O(|S|)$ quadtree build | Wall mask domain signature | Sublinear on repetitive/warm grids | Node cache $\le N_{\max}$ | `PROVED_EXACT` (per-domain hash key) | Overhead exceeds bitboard C11 for tiny $T$ / chaotic dense cold grids |
| **Hankel / BM Prefix Fit** | Black-box integer sequences | $O(d_{\max}^3)$ / $O(m^2)$ | Held-out tail check | $O(d^3 \log T)$ | $O(d^2)$ | `EMPIRICALLY_SUPPORTED` (NEVER proved) | Piecewise traps, non-linear maps, finite precision |

