# Formal Mathematical Model — S3 Predictive Compute V2

## 1. Discrete Dynamical Execution

An iterative computation initializes state $s_0 \in S$ and applies a deterministic step operator $F: S \to S$ for $T \in \mathbb{N}$ steps:
$$s_T = F^T(s_0), \quad F^0(s_0) = s_0, \quad F^{t+1}(s_0) = F(F^t(s_0)).$$

Equivalence requires semantic identity within the declared **Arithmetic Domain** $\mathcal{D}$:
$$\hat{s}_T \equiv_{\mathcal{D}} F^T(s_0).$$

## 2. Separated Arithmetic Domains

| Domain Token | Mathematical Structure | Overflow / Rounding Semantics | Eligibility |
|---|---|---|---|
| `INT_UNBOUNDED` | $\mathbb{Z}$ | Exact arbitrary precision | Full exact affine/linear closure |
| `I64_CHECKED` | Signed $[-2^{63}, 2^{63}-1]$ | Must not overflow at any intermediate or final step | Eligible iff certified within $[ -2^{63}, 2^{63}-1 ]$ or verified at runtime/intervals |
| `I64_WRAPPING` | $\mathbb{Z} / 2^{64}\mathbb{Z}$ | Two's-complement wrap-around | Eligible mod $2^{64}$ (`A^T mod 2^64`) |
| `MODULAR` | $\mathbb{Z} / m\mathbb{Z}$ ($m \ge 1$) | Exact modular reduction | Eligible iff loop applies uniform `(expr) mod m` |
| `GF2` | $\mathbb{F}_2^W$ | Bitwise XOR addition / AND multiply | Linear CA rules (Rule 90, Rule 150) |
| `F64` | IEEE-754 binary64 | Non-associative rounding & NaN/Inf | **Rejected by default** for closed-form algebraic rewrites |

## 3. Augmented Affine & Linear Recurrence Operator

A coupled loop over state vector $x_t \in \mathcal{D}^d$ updating as
$$x_{t+1} = A x_t + b, \quad A \in \mathcal{D}^{d \times d},\; b \in \mathcal{D}^d$$
is represented identically in homogeneous block form of dimension $d + 1$:
$$\tilde{A} = \begin{pmatrix} A & b \\ 0 & 1 \end{pmatrix}, \qquad \tilde{x}_t = \begin{pmatrix} x_t \\ 1 \end{pmatrix}, \qquad \tilde{x}_T = \tilde{A}^T \tilde{x}_0.$$
Computing $\tilde{A}^T$ via binary exponentiation evaluates $x_T$ in $O(d^3 \log T)$ arithmetic operations (exact over $\mathbb{Z}$ or reduced $\bmod\, m$ at every matrix product to bound coefficient growth).

### Scalar Case ($d = 1$)
For $x_{t+1} = a x_t + b$:
$$\tilde{A}^T = \begin{pmatrix} a^T & b \sum_{k=0}^{T-1} a^k \\ 0 & 1 \end{pmatrix}.$$
Computing $(a^T, \sum_{k=0}^{T-1} a^k)$ via divide-and-conquer binary exponentiation avoids division by $(a - 1)$, handles $a = 0$, $a = 1$, negative $a$, and modular rings with zero non-invertible divisors identically!

## 4. GF(2) Linear Cellular Automata ($x_{t+1} = A x_t$ over $\mathbb{F}_2$)

For 1D width $W$ binary grid $x_t \in \{0, 1\}^W$:
- **Rule 90:** $x_{t+1, i} = x_{t, i-1} \oplus x_{t, i+1}$.
- **Rule 150:** $x_{t+1, i} = x_{t, i-1} \oplus x_{t, i} \oplus x_{t, i+1}$.
- **Fixed-zero boundary:** out-of-range neighbor indices contribute $0$.
- **Periodic (toroidal) boundary:** indices wrap modulo $W$.

Since each row $i$ depends $\mathbb{F}_2$-linearly on $x_t$, the global transition is matrix multiplication $x_{t+1} = A x_t$ over $\mathbb{F}_2$. Using $W$-bit Python integers as dense bit-packed rows (or C11 word arrays), matrix composition $C = M \cdot N$ uses XOR of rows selected by set bits:
$$C_{i,\cdot} = \bigoplus_{k : M_{i,k} = 1} N_{k,\cdot}.$$
Thus $A^T x_0$ runs in $O(\log T)$ Boolean matrix squarings with exact identity $\forall T \ge 0,\; \forall x_0 \in \mathbb{F}_2^W$.

## 5. Wall-Aware Hashlife V2 Domain Keying

For a finite grid $[0, H) \times [0, W)$ with absorbing dead boundary (`0` outside bounds), a quadtree tile covering coordinates $[r_0, r_0 + 2^k) \times [c_0, c_0 + 2^k)$ is paired with a quantized boundary-clipping signature $\delta = (\text{clip\_top}, \text{clip\_bot}, \text{clip\_left}, \text{clip\_right})$ representing distances (clamped to evaluation radius) to each grid wall. Any cell computed outside $[0, H) \times [0, W)$ is masked to $0$. Caching results keyed by `(node, step_log2, delta_signature)` preserves exact semantic isolation between wall-adjacent tiles and deep interior tiles ($\delta = (\infty,\infty,\infty,\infty)$) while recovering Hashlife sharing for interior regions.

## 6. Cost Model

$$T_{\text{total}} = T_{\text{disc}} + T_{\text{ver}} + T_{\text{accel}},$$
compared against conventional execution time $T_{\text{conv}} \approx T \cdot c_{\text{step}}$. Acceleration is selected only if certified sound AND predicted $T_{\text{total}} < \eta \cdot T_{\text{conv}}$ (with safety margin $\eta < 1$).

