# Proof Obligations and Correctness Taxonomy — S3 Predictive Compute V2

## 1. Eight-Tier Correctness Taxonomy (`CorrectnessClass`)

| Class | Meaning | Allowed for Default Opt-In Acceleration? |
|---|---|---|
| `FORMALLY_PROVED` | Algebraic identity derived directly from inspected S3 IR / closed mathematical law with zero unresolved domain assumptions (e.g., $\mathbb{Z}$, $\mathbb{Z}/m\mathbb{Z}$, $\mathbb{F}_2^W$, or exact Brent witness). | **Yes** |
| `MATHEMATICALLY_PROVED_WITH_DECLARED_ASSUMPTIONS` | Sound under explicitly recorded and verified runtime constraints (e.g., `i64` no-overflow interval proved over $[0, T]$, non-negative trip count). | **Yes (only if declared assumptions hold)** |
| `EXHAUSTIVELY_VERIFIED_FINITE_DOMAIN` | Checked over every single state/input in a small finite domain ($2^W$ states or complete basis + linearity). | **Yes (within verified domain)** |
| `DIFFERENTIALLY_TESTED` | Matched conventional execution across multi-point test inputs/steps, without complete symbolic proof. | Audit/Diagnostic only (never promoted to formal proof) |
| `EMPIRICALLY_SUPPORTED` | Black-box prefix fit (e.g., Hankel/Berlekamp-Massey with held-out tail). **Not mathematically proved for unseen indices.** | **Only if caller explicitly authorizes empirical mode** |
| `UNVERIFIED` | Candidate pattern not yet verified. | **No** (fallback required) |
| `COUNTEREXAMPLE_FOUND` | Verification produced an explicit mismatch witness. | **No** (must reject) |
| `REJECTED` | Pattern fails static/semantic preconditions (side effects, `f64`, overflow, nonlinearity). | **No** (must reject) |

## 2. Mandatory Proof Obligations by Family

### A. S3 IR Affine & Linear Loops (`predictive_recognizer` + `predictive_verifier`)
1. `SINGLE_ENTRY_NATURAL_LOOP`: Preheader dominates header; single latching backedge; single loop-exit condition comparing induction variable `i` against loop-invariant upper bound `N` (`0 <= i < N`).
2. `PURE_NO_SIDE_EFFECTS`: All instructions inside loop body pass `instruction_memory_effect` without external `WRITE`, I/O, calls with side effects, or aliasing writes.
3. `AFFINE_TRANSITION_EXTRACTABLE`: Each loop-carried variable `x_k` updates strictly via integer constant/loop-invariant coefficients $x' = A x + b$.
4. `ARITHMETIC_DOMAIN_EXACT`: Operations use `i64` (no `f64` reductions or floating-point rounding); if modular reduction `(expr) % m` wraps state identically on every iteration, domain is `MODULAR`; otherwise `I64_CHECKED` requires explicit **interval / extremal bound verification** proving $|v_t| < 2^{63}$ for all $0 \le t \le T$ (monotone or exact final-matrix check before substituting).
5. `INDUCTION_BASE_AND_STEP`: Symbolic algebraic verifier confirms $M \cdot v + b$ equals the extracted IR expression on symbolic/basis states, and differential IR execution matches at $t \in \{0, 1, 2, \min(T, 5)\}$.

### B. GF(2) Linear Cellular Automata (Rule 90, Rule 150)
1. `DETERMINISTIC_F2_STATE`: Input bits in $\{0, 1\}^W$.
2. `ZERO_HOMOGENEITY`: $F(0) = 0$ (rejects affine-with-constant or Birth-on-0 rules).
3. `ADDITIVITY_OVER_F2`: $F(e_i \oplus x) = F(e_i) \oplus F(x)$ tested against unit basis vectors $e_0,\dots,e_{W-1}$ and randomized probes (for linear rules, additivity over standard basis + additivity on probe pairs $F(u \oplus v) = F(u) \oplus F(v)$ characterizes linearity and catches nonlinear terms like `b & c` in Rule 30 / Rule 110!).

### C. Brent Finite-State Cycle Jumping
1. `BUFFER_ISOLATION`: All state snapshots copied (`_safe_step`) so shared mutable buffers cannot alias tortoise and hare.
2. `EXACT_BYTE_WITNESS`: $F^\lambda(x_\mu) == x_\mu$ verified by canonical byte equality across the complete cycle interval $[x_\mu, x_{\mu+\lambda}]$.

### D. Hashlife V1 & V2
1. `UNBOUNDED_LIGHTCONE_SAFETY` (V1): Distance from active bounding box to finite grid boundary strictly exceeds `steps` generations.
2. `DOMAIN_MASK_ISOLATION` (V2): Canonical quadtree cache key includes bounded wall-distance signature so clipped absorbing-boundary evaluations cannot alias interior evaluations.

## 3. Verification Honesty Note

No external SMT solver (`z3`) is installed locally. Therefore, formal obligations use exact pure-Python symbolic polynomial/affine normalization, interval overflow bounds, exhaustive small-domain enumeration, and multi-step differential emulation — all strictly deterministic, inspectable, and independently re-runnable.

