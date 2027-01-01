# Research Questions — S3 Predictive Compute V2

1. **RQ1 (IR-Level Mathematical Structure Recognition):**
   Can static analysis over S3 SSA-like IR (`ControlFlowGraph`, `DominatorTree`, `LoopInfo`, `MemoryEffect`) reliably recognize pure scalar affine recurrences ($x_{t+1} = a x_t + b$), small linear vector recurrences ($x_{t+1} = A x_t$), and small affine systems ($x_{t+1} = A x_t + b$) while cleanly rejecting side effects, memory aliasing, early-exit branches, non-invariant coefficients, and non-associative `f64` loops?

2. **RQ2 (Formal & Empirical Proof Separation):**
   How can a compiler subsystem emit structured `ProofObligation` records and independent verification certificates that strictly separate `FORMALLY_PROVED` / `MATHEMATICALLY_PROVED_WITH_DECLARED_ASSUMPTIONS` transformations from `EMPIRICALLY_SUPPORTED` black-box fits — and prevent finite `i64` overflow bugs when $T$ pushes intermediate or final values outside $[-2^{63}, 2^{63}-1]$?

3. **RQ3 (Decidable Subclasses of Cellular Automata — GF(2) Linear Rules):**
   For finite 1D Rule 90 and Rule 150 under periodic and fixed-zero boundaries, what is the exact speedup and numerical parity of bit-packed $O(W^2 \log T)$ transition exponentiation $A^T x_0$ vs conventional stepping and Brent cycle jumping at horizons up to $T = 10^{12}$, and does an algebraic linearity test cleanly reject nonlinear Rule 30 / Rule 110?

4. **RQ4 (Finite-Boundary Hashlife V2):**
   Can domain-masked canonical quadtree nodes (`(node, domain_state)`) make Hashlife exact on finite absorbing-wall $W \times H$ Conway/HighLife grids without polluting interior caches, and across what grid sizes $W \times H$, horizons $T$, and cold vs warm cache workloads does Hashlife V2 achieve genuine wall-clock speedup over native C11 bit-packed simulation?

5. **RQ5 (Python vs Native C11 Runtime Overhead):**
   To what extent was V1 Brent/CA overhead caused by Python loop dispatch and `array` copying rather than algorithmic complexity, and how much wall-clock latency disappears with a C11 native cycle detector and bit-packed steppers?

6. **RQ6 (Cost-Model Strategy Selection & Break-Even):**
   Can an explicit cost model $T_{\text{total}} = T_{\text{disc}} + T_{\text{ver}} + T_{\text{accel}}$ accurately prevent predictive slowdowns on short-horizon ($T \le 50$) or chaotic workloads while maximizing net speedup on large-$T$ and warm/amortized multi-query runs?

